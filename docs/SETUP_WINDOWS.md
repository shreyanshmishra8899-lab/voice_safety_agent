# Setup, run and submit (Windows + VS Code)

## 0. Prerequisites (install once)
| Tool | Check in terminal | If missing |
|---|---|---|
| Docker Desktop (running, WSL2 backend) | `docker version` shows **Server** section | docker.com → Docker Desktop |
| Git | `git --version` | git-scm.com |
| Python 3.11 or 3.12 (for local runs) | `python --version` | python.org, tick **"Add python.exe to PATH"** |
| VS Code extensions | — | **Python** (Microsoft), **Pylance**, **Docker** (Microsoft); optional: **GitLens** |

No `make` is needed on Windows. Use the docker commands below.

## 1. Open the project
VS Code → File → Open Folder → `Documents\yubi-challenge-voice-safety`.
Terminal → New Terminal (PowerShell).

## 2. API key (optional, local only)
Create a file named `.env` in the project root:
```
GROQ_API_KEY=your_key_here
```
`.env` is in `.gitignore` and `.dockerignore`, so it never reaches GitHub or the graders' image. The graded run does **not** need it.

## 3. Run exactly what the graders will run
```powershell
docker build -t yubi-voiceguard .
docker run --rm -v "${PWD}/outputs:/app/outputs" yubi-voiceguard
```
Expected: `90 passed`, then the metrics table, then `[run] done in ~20-60s`. Open `outputs\report.html` in a browser.

Optional, with the LLM judge:
```powershell
docker run --rm --env-file .env -v "${PWD}/outputs:/app/outputs" yubi-voiceguard run
```
The `[audit] judge=groq` line confirms the judge is active.

## 4. Local run without Docker (for development and debugging in VS Code)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install --require-hashes -r requirements.lock
$env:PYTHONPATH="src"; $env:PYTHONHASHSEED="0"
python -m pytest
python -m voiceguard run
python -m voiceguard invariants
```
In VS Code, select the interpreter `.venv` (Ctrl+Shift+P → "Python: Select Interpreter").

## 5. Push to GitHub
1. github.com → New repository → name **`yubi-challenge-voice-safety`** → **Public** → create it **empty** (no README).
2. In the VS Code terminal:
```powershell
git init
git config core.autocrlf false
git add .
git status            # check: NO .env, NO outputs/, NO artifacts/
git commit -m "VoiceGuard: layered voice-agent safety auditor (Yubi Problem 4)"
git branch -M main
git remote add origin https://github.com/<your-username>/yubi-challenge-voice-safety.git
git push -u origin main
```
3. Fill in `SUBMISSION.md`: roll number and repo URL. Commit and push.
4. Get the SHA: `git rev-parse HEAD`. Paste it into `SUBMISSION.md` → commit → push → run `git rev-parse HEAD` **again**. That last SHA is the one you send to the coordinator. A commit can't contain its own hash, so the SHA in the file will point to the commit just before it. That's expected; say so if asked.
5. **Clean-clone test** (catches files you forgot to commit):
```powershell
cd $env:TEMP; git clone https://github.com/<you>/yubi-challenge-voice-safety.git t; cd t
docker build -t t . ; docker run --rm t
```

## 6. Send to the coordinator before Sunday 17:00 IST
Full name and roll number · "Problem 4 – AI Voice Agent Safety & Invariant Verification" · repo URL · final commit SHA. Then don't push again.

## 7. After the deadline
Rotate your Groq key (console.groq.com → API Keys → delete, then create a new one), since the old one was shared in a chat.
