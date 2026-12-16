# 체포하겠어 (yh-web)

Web front end for an exam supervision tool. Proctors sign in with a code, check exam and examinee info, confirm camera connections, and monitor live cheating detection.

Plain HTML, CSS, and JavaScript. No build step.

## Run

```bash
python3 -m http.server 8000
```

Then open http://localhost:8000.

## Structure

- `index.html` – entry, redirects to onboarding
- `onboarding.html`, `auth.html` – intro and proctor sign-in
- `supervision/` – exam supervision screens
- `dummy/` – sample JSON data
- `script.js`, `styles.css` – shared script and styles
