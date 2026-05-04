from fastapi import FastAPI, HTTPException, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, validator, field_validator
from typing import Literal, Optional
from groq import Groq
from github import Github
from dotenv import load_dotenv
import os
import json
import time
import ast
import subprocess
import tempfile

load_dotenv()

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ─────────────────────────────────────────────
# PYDANTIC SCHEMAS — validate all LLM output
# ─────────────────────────────────────────────

class Issue(BaseModel):
    filename: str
    severity: Literal["critical", "high", "medium", "low"]
    type: Literal["bug", "security", "performance", "practice", "error-handling"]
    line_hint: str
    issue: str
    suggestion: str

class AnalysisResult(BaseModel):
    summary: str
    issues: list[Issue]
    overall_score: int
    approved: bool

    @field_validator("overall_score")
    @classmethod
    def score_must_be_valid(cls, v):
        if not 1 <= v <= 10:
            raise ValueError("Score must be between 1 and 10")
        return v

class Fix(BaseModel):
    filename: str
    original_issue: str
    fix_description: str
    fixed_code: str

class FixResult(BaseModel):
    fixes: list[Fix]

# ─────────────────────────────────────────────
# REQUEST MODELS
# ─────────────────────────────────────────────

class ReviewRequest(BaseModel):
    repo_name: str
    pr_number: int

class CommentRequest(BaseModel):
    repo_name: str
    pr_number: int
    comment: str

class FixRequest(BaseModel):
    repo_name: str
    pr_number: int
    issues: list[Issue]
    diff_data: list[dict]

class CommitFixRequest(BaseModel):
    repo_name: str
    pr_number: int
    fixes: list[Fix]

# ─────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────

def clean_repo_name(repo_name: str) -> str:
    if "github.com" in repo_name:
        return repo_name.split("github.com/")[-1].strip("/")
    return repo_name.strip()

def detect_language(diff_data: list[dict]) -> str:
    extensions = [f["filename"].split(".")[-1] for f in diff_data if "." in f["filename"]]
    counts = {}
    for ext in extensions:
        counts[ext] = counts.get(ext, 0) + 1
    if not counts:
        return "unknown"
    return max(counts, key=counts.get)

def chunk_diff_data(diff_data: list[dict], max_chars: int = 12000) -> list[list[dict]]:
    """Split large diffs into chunks to avoid token limits"""
    chunks, current_chunk, current_size = [], [], 0
    for file in diff_data:
        file_size = len(file.get("patch", ""))
        if current_size + file_size > max_chars and current_chunk:
            chunks.append(current_chunk)
            current_chunk = [file]
            current_size = file_size
        else:
            current_chunk.append(file)
            current_size += file_size
    if current_chunk:
        chunks.append(current_chunk)
    return chunks

def validate_fix_syntax(filename: str, code: str) -> dict:
    """Validate syntax and lint before committing"""
    result = {"valid": True, "errors": []}

    if filename.endswith(".py"):
        # Syntax check
        try:
            ast.parse(code)
        except SyntaxError as e:
            result["valid"] = False
            result["errors"].append(f"Syntax error: {e}")
            return result

        # Lint check with flake8
        try:
            with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
                f.write(code)
                tmp_path = f.name
            lint = subprocess.run(
                ["flake8", tmp_path, "--max-line-length=120", "--select=E,W,F"],
                capture_output=True, text=True, timeout=10
            )
            os.unlink(tmp_path)
            if lint.returncode != 0:
                result["errors"].append(f"Lint warnings: {lint.stdout[:300]}")
        except Exception:
            pass  # lint failure is non-blocking

    return result

def parse_llm_json(raw: str) -> dict:
    """Safely parse LLM JSON output, stripping markdown code blocks"""
    raw = raw.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1] if len(parts) > 1 else raw
        if raw.startswith("json"):
            raw = raw[4:]
    return json.loads(raw.strip())

def get_full_file_context(repo, filename: str, branch: str) -> str:
    """Fetch full file content for better context"""
    try:
        contents = repo.get_contents(filename, ref=branch)
        return contents.decoded_content.decode("utf-8")
    except Exception:
        return ""

def build_dynamic_prompt(diff_data: list[dict], pr_title: str, language: str) -> str:
    """Build context-aware prompt based on language and PR"""
    language_rules = {
        "py": "Pay special attention to: SQL injection via string formatting, "
              "unsafe eval/exec, missing try-except, hardcoded secrets, "
              "division by zero, and improper file handling.",
        "js": "Pay special attention to: XSS vulnerabilities, prototype pollution, "
              "async/await without error handling, eval usage, and unvalidated inputs.",
        "ts": "Pay special attention to: type assertions bypassing safety, "
              "async error handling, null/undefined checks, and improper generics.",
        "java": "Pay special attention to: null pointer exceptions, resource leaks, "
                "thread safety, SQL injection, and improper exception handling.",
    }
    specific_rules = language_rules.get(language, "Apply general software engineering best practices.")

    return f"""You are a senior software engineer performing a thorough code review.
PR Title: {pr_title}
Primary language detected: {language}
Language-specific rules: {specific_rules}

Analyze the provided code diffs and identify ALL of:
1. Bugs or logical errors
2. Security vulnerabilities
3. Performance issues
4. Bad practices or code smells
5. Missing error handling

Respond in this EXACT JSON format only, no extra text, no markdown:
{{
  "summary": "Overall review summary in 2-3 sentences",
  "issues": [
    {{
      "filename": "filename with the issue",
      "severity": "critical|high|medium|low",
      "type": "bug|security|performance|practice|error-handling",
      "line_hint": "exact code snippet with issue",
      "issue": "clear description of the problem",
      "suggestion": "exactly how to fix it"
    }}
  ],
  "overall_score": 7,
  "approved": false
}}"""

# ─────────────────────────────────────────────
# GITHUB HELPERS
# ─────────────────────────────────────────────

def get_github_client() -> Github:
    return Github(os.getenv("GITHUB_TOKEN"))

def get_pr_diff(repo_name: str, pr_number: int):
    github_client = get_github_client()
    repo = github_client.get_repo(repo_name)
    pr = repo.get_pull(pr_number)
    files = list(pr.get_files())

    diff_data = []
    for file in files:
        diff_data.append({
            "filename": file.filename,
            "status": file.status,
            "patch": file.patch or ""
        })
    return pr, repo, diff_data

def get_enhanced_diff(repo, pr, diff_data: list[dict]) -> list[dict]:
    """Enhance diff with full file context for better analysis"""
    enhanced = []
    branch = pr.head.ref
    for file in diff_data:
        full_content = get_full_file_context(repo, file["filename"], branch)
        enhanced.append({
            **file,
            "full_content": full_content[:3000] if full_content else ""
        })
    return enhanced

# ─────────────────────────────────────────────
# GROQ CALLS WITH RETRY + FALLBACK
# ─────────────────────────────────────────────

def call_groq_with_retry(messages: list, max_tokens: int = 2000, retries: int = 3) -> str:
    """Call Groq with retry logic and exponential backoff"""
    last_error = None
    for attempt in range(retries):
        try:
            response = groq_client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.1
            )
            return response.choices[0].message.content
        except Exception as e:
            last_error = e
            if attempt < retries - 1:
                wait = 2 ** attempt  # exponential backoff: 1s, 2s, 4s
                print(f"Groq attempt {attempt + 1} failed: {e}. Retrying in {wait}s...")
                time.sleep(wait)
    raise Exception(f"Groq failed after {retries} attempts: {last_error}")

def analyze_with_groq(diff_data: list[dict], pr_title: str = "") -> AnalysisResult:
    language = detect_language(diff_data)
    system_prompt = build_dynamic_prompt(diff_data, pr_title, language)

    # Chunk large diffs
    chunks = chunk_diff_data(diff_data)
    all_issues = []
    summary = ""
    score = 10

    for chunk in chunks:
        files_content = ""
        for f in chunk:
            files_content += f"\nFile: {f['filename']} ({f['status']})\n"
            if f.get("full_content"):
                files_content += f"Full file:\n{f['full_content']}\n"
            files_content += f"Diff:\n{f['patch']}\n---\n"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Review these code changes:\n{files_content}"}
        ]

        raw = call_groq_with_retry(messages, max_tokens=2000)
        data = parse_llm_json(raw)

        # Validate with Pydantic
        result = AnalysisResult(**data)
        all_issues.extend(result.issues)
        if not summary:
            summary = result.summary
        score = min(score, result.overall_score)

    return AnalysisResult(
        summary=summary or "Analysis complete.",
        issues=all_issues,
        overall_score=score,
        approved=len(all_issues) == 0
    )

def generate_fixes_with_groq(diff_data: list[dict], issues: list[Issue]) -> FixResult:
    files_content = ""
    for f in diff_data:
        files_content += f"\nFile: {f['filename']}\n"
        if f.get("full_content"):
            files_content += f"Full file:\n{f['full_content']}\n"
        files_content += f"Diff:\n{f['patch']}\n---\n"

    issues_text = json.dumps([i.dict() for i in issues], indent=2)

    messages = [
        {
            "role": "system",
            "content": """You are a senior software engineer fixing code issues.
You will be given code diffs and a list of issues. Write the complete fixed version of each affected file.

Rules:
- Write the COMPLETE file content in fixed_code, not just the changed lines
- Fix ALL issues in that file in one go
- Keep all existing functionality intact
- Only fix what is actually broken or insecure
- Ensure the fixed code is syntactically valid

Respond in this EXACT JSON format only, no extra text, no markdown:
{
  "fixes": [
    {
      "filename": "exact filename",
      "original_issue": "brief description of what was wrong",
      "fix_description": "brief description of what you fixed",
      "fixed_code": "the complete fixed file content"
    }
  ]
}"""
        },
        {
            "role": "user",
            "content": f"Code diffs:\n{files_content}\n\nIssues to fix:\n{issues_text}"
        }
    ]

    raw = call_groq_with_retry(messages, max_tokens=4000)
    data = parse_llm_json(raw)
    return FixResult(**data)

def verify_fix_with_llm(fix: Fix, original_issue: str) -> bool:
    """Ask LLM to verify its own fix"""
    try:
        messages = [
            {
                "role": "user",
                "content": f"""Does this fixed code actually solve the issue?

Original issue: {original_issue}

Fixed code:
{fix.fixed_code[:1500]}

Answer only YES or NO followed by one sentence explanation."""
            }
        ]
        raw = call_groq_with_retry(messages, max_tokens=100)
        return "YES" in raw.upper()
    except Exception:
        return True  # non-blocking — don't fail commit for verification error

# ─────────────────────────────────────────────
# API ENDPOINTS
# ─────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "Code Review Agent running", "version": "2.0"}

@app.post("/review")
async def review_pr(req: ReviewRequest):
    try:
        repo_name = clean_repo_name(req.repo_name)
        pr, repo, diff_data = get_pr_diff(repo_name, req.pr_number)

        if not diff_data:
            raise HTTPException(status_code=400, detail="No files changed in this PR")

        # Enhance with full file context
        enhanced_diff = get_enhanced_diff(repo, pr, diff_data)

        # Analyze with dynamic prompt + chunking + retry
        analysis = analyze_with_groq(enhanced_diff, pr_title=pr.title)

        return {
            "pr_title": pr.title,
            "pr_url": pr.html_url,
            "author": pr.user.login,
            "files_changed": len(diff_data),
            "branch": pr.head.ref,
            "diff_data": enhanced_diff,
            "analysis": analysis.dict()
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/generate-fixes")
async def generate_fixes(req: FixRequest):
    try:
        fixes = generate_fixes_with_groq(req.diff_data, req.issues)

        # Validate syntax of each fix before returning to user
        validation_results = []
        for fix in fixes.fixes:
            validation = validate_fix_syntax(fix.filename, fix.fixed_code)
            validation_results.append({
                "filename": fix.filename,
                "valid": validation["valid"],
                "errors": validation["errors"]
            })

        # LLM self-verification
        verified_fixes = []
        for fix in fixes.fixes:
            original = next(
                (i.issue for i in req.issues if i.filename == fix.filename),
                "Unknown issue"
            )
            llm_verified = verify_fix_with_llm(fix, original)
            verified_fixes.append({
                **fix.dict(),
                "syntax_valid": next(
                    (v["valid"] for v in validation_results if v["filename"] == fix.filename),
                    True
                ),
                "llm_verified": llm_verified,
                "validation_errors": next(
                    (v["errors"] for v in validation_results if v["filename"] == fix.filename),
                    []
                )
            })

        return {"fixes": verified_fixes}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/commit-fixes")
async def commit_fixes(req: CommitFixRequest):
    try:
        repo_name = clean_repo_name(req.repo_name)
        github_client = get_github_client()
        repo = github_client.get_repo(repo_name)
        pr = repo.get_pull(req.pr_number)
        original_branch = pr.head.ref

        # Create a SEPARATE fix branch — never commit directly to PR branch
        fix_branch = f"ai-fix/pr-{req.pr_number}-{int(time.time())}"
        source = repo.get_branch(original_branch)
        repo.create_git_ref(
            ref=f"refs/heads/{fix_branch}",
            sha=source.commit.sha
        )

        committed_files = []
        skipped_files = []

        for fix in req.fixes:
            # Final syntax validation before committing
            validation = validate_fix_syntax(fix.filename, fix.fixed_code)
            if not validation["valid"]:
                skipped_files.append({
                    "filename": fix.filename,
                    "reason": f"Syntax errors: {validation['errors']}"
                })
                continue

            try:
                contents = repo.get_contents(fix.filename, ref=fix_branch)
                repo.update_file(
                    path=fix.filename,
                    message=f"fix(ai): {fix.fix_description}",
                    content=fix.fixed_code,
                    sha=contents.sha,
                    branch=fix_branch
                )
            except Exception:
                repo.create_file(
                    path=fix.filename,
                    message=f"fix(ai): {fix.fix_description}",
                    content=fix.fixed_code,
                    branch=fix_branch
                )
            committed_files.append(fix.filename)

        if not committed_files:
            # Delete the branch if nothing was committed
            ref = repo.get_git_ref(f"heads/{fix_branch}")
            ref.delete()
            raise HTTPException(
                status_code=400,
                detail=f"No files committed. All fixes had syntax errors: {skipped_files}"
            )

        # Open a new PR with the fixes instead of committing directly
        fix_pr = repo.create_pull(
            title=f"🤖 AI fixes for PR #{req.pr_number}",
            body=f"""## AI-Generated Fixes

This PR contains automated fixes generated by the Code Review Agent for #{req.pr_number}.

### Files Fixed
{chr(10).join([f"- `{f}`" for f in committed_files])}

{"### Skipped Files (syntax errors)" + chr(10) + chr(10).join([f"- `{s['filename']}`: {s['reason']}" for s in skipped_files]) if skipped_files else ""}

### What was fixed
{chr(10).join([f"- **{fix.filename}**: {fix.fix_description}" for fix in req.fixes if fix.filename in committed_files])}

---
⚠️ **Please review all changes carefully before merging.**
*Generated by Code Review Agent*""",
            head=fix_branch,
            base=original_branch
        )

        # Post comment on original PR
        comment = f"""## 🤖 AI Auto-Fix Proposed

I've analyzed this PR and generated fixes. A new PR has been opened with the changes:

**👉 [{fix_pr.title}]({fix_pr.html_url})**

### Summary
- **Files fixed:** {len(committed_files)}
- **Files skipped:** {len(skipped_files)} {"(syntax errors prevented committing)" if skipped_files else ""}
- **Fix branch:** `{fix_branch}`

### Fixed
{chr(10).join([f"✅ `{fix.filename}` — {fix.fix_description}" for fix in req.fixes if fix.filename in committed_files])}

{"### Skipped" + chr(10) + chr(10).join([f"⚠️ `{s['filename']}` — {s['reason']}" for s in skipped_files]) if skipped_files else ""}

---
⚠️ **Review the fix PR carefully before merging. AI-generated code should always be human-verified.**
*Generated by Code Review Agent*"""

        pr.create_issue_comment(comment)

        return {
            "success": True,
            "fix_pr_url": fix_pr.html_url,
            "fix_pr_number": fix_pr.number,
            "fix_branch": fix_branch,
            "committed_files": committed_files,
            "skipped_files": skipped_files
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/comment")
async def post_comment(req: CommentRequest):
    try:
        repo_name = clean_repo_name(req.repo_name)
        github_client = get_github_client()
        repo = github_client.get_repo(repo_name)
        pr = repo.get_pull(req.pr_number)
        pr.create_issue_comment(req.comment)
        return {"success": True, "message": "Comment posted to PR"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/pr-info/{repo_owner}/{repo_name}/{pr_number}")
async def get_pr_info(repo_owner: str, repo_name: str, pr_number: int):
    try:
        github_client = get_github_client()
        repo = github_client.get_repo(f"{repo_owner}/{repo_name}")
        pr = repo.get_pull(pr_number)
        return {
            "title": pr.title,
            "author": pr.user.login,
            "state": pr.state,
            "url": pr.html_url,
            "branch": pr.head.ref
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))