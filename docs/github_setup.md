# GitHub setup (Windows PowerShell)

1. Install Git for Windows and GitHub CLI: https://cli.github.com/
2. Authenticate:

```powershell
gh auth login
gh auth status
```

3. Change to the existing project root (replace with your actual path):

```powershell
Set-Location "D:\Psychology-Knowledge-Distillation"
```

4. Extract this starter ZIP and copy its contents into the project root. Merge folders; do not overwrite your source files.

5. Review `.gitignore` and check what Git will stage:

```powershell
git init
git branch -M main
git status --short
```

6. Stage only reviewed code, documentation, configurations and curated results. Do not stage `data/` wholesale until licensing and content have been reviewed:

```powershell
git add README.md .gitignore .gitattributes CITATION.cff docs
git add configs src scripts
git add results reports paper experiments
git status
```

Omit any `git add` line for a folder that does not exist. Inspect `git status` carefully. Then commit:

```powershell
git commit -m "Initial research repository structure and audited artifacts"
```

7. Create the private repository and push:

```powershell
gh repo create psychology-knowledge-distillation --private --source . --remote origin --push
```

8. Verify:

```powershell
git remote -v
git status
gh repo view --web
```

If the repository already exists, add its URL as `origin` and push `main`. Do not publish source PDFs, credentials, model weights, adapters, or large generated arrays.
