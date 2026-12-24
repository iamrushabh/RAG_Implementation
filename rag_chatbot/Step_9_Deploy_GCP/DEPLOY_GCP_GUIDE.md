# Step 9 (Google Cloud): Put the Business App Online with Cloud Run (Step by Step)

This is the **Google Cloud** version of `DEPLOY_AZURE_GUIDE.md`. The app and the container are **the same**: only the cloud commands change.

```
Your laptop ──upload (28 MB)──► Cloud Build ──► Artifact Registry ──► Cloud Run ──► https://technova-hr-....run.app
                                 builds the box   stores the box        runs the box    the link for the business
```

| Azure name | Google Cloud name | What it is |
|---|---|---|
| Resource group | **Project** | A folder for everything |
| Container Registry | **Artifact Registry** | Private store for your containers |
| `az acr build` | **Cloud Build** | Builds the container in the cloud |
| Container Apps | **Cloud Run** | Runs the container and gives a link |
| Secret | **Secret Manager** | Keeps the Gemini key safe |

> Before you start, try the app on your laptop: Part A of `DEPLOY_AZURE_GUIDE.md`. Part B there explains the `Dockerfile`.

---

## The files (already in the project)

Same as for Azure, plus one:

| File | What it does |
|---|---|
| `Dockerfile`, `.dockerignore` | The container recipe, and which files go **into** the container |
| **`.gcloudignore`** | Which files are **uploaded** to Google Cloud: only the 4 folders the app needs (about 28 MB). Never `.env` |

---

## Step 1: Google Cloud account and billing (one time)

1. Go to https://console.cloud.google.com and log in with your Google account.
2. Start the **free trial** (new accounts get free credits). Google asks for a **payment method** to check who you are: the billing page shows which methods (cards, and in some countries UPI) it accepts for your account.

> 💡 The same **billing account** can also pay for Gemini. In Google AI Studio → your API key → **Set up billing**, pick it: then the 500-a-day free limit is gone.

## Step 2: Install the Google Cloud CLI (one time)

```powershell
winget install --exact --id Google.CloudSDK
```

(Or download the installer: https://cloud.google.com/sdk/docs/install)

**Close VS Code completely and open it again**, then check:

```powershell
gcloud --version
```

✅ **You should see** `Google Cloud SDK 5xx.x.x`.

## Step 3: Log in

```powershell
gcloud auth login
```

A browser opens: log in with the same Google account.

## Step 4: Create a project and choose the names

⚠️ Use **this same terminal window** for all next steps.

```powershell
$PROJECT = "technova-hr-" + (Get-Random -Maximum 99999)   # must be unique in all of Google Cloud
$REGION  = "asia-south1"                                   # Mumbai
$REPO    = "technova"                                      # the store for the containers
$APP     = "technova-hr"
$IMAGE   = "$REGION-docker.pkg.dev/$PROJECT/$REPO/technova-hr"
$PROJECT                                                   # prints the project id
```

✍️ **Write down the project id** it prints (for example `technova-hr-48213`).

Create the project and make it the default:

```powershell
gcloud projects create $PROJECT --name="TechNova HR"
gcloud config set project $PROJECT
```

**Link billing to the project** (easiest in the browser): https://console.cloud.google.com/billing/linkedaccount → choose your project → **Link a billing account**.

> Without billing, the next step fails with `Billing account for project ... is not found`.

## Step 5: Switch on the services (one time, about 1 minute)

```powershell
gcloud services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com secretmanager.googleapis.com
```

## Step 6: Create the store for your containers

```powershell
gcloud artifacts repositories create $REPO --repository-format=docker --location=$REGION
```

## Step 7: Build the container in the cloud

**Run it from the project folder** (where the `Dockerfile` is):

```powershell
cd $HOME\Desktop\Tech_Nova_Solutions
gcloud builds submit --tag "${IMAGE}:v1" .
```

**What happens:** your laptop uploads about 28 MB (`.gcloudignore`). Google downloads Python, torch and the models on **its** fast network and builds the box. It uses the **free** build machine, so it takes **about 25–35 minutes**. (Want it faster? Add `--machine-type=e2-highcpu-8`: about 10 minutes, but about ₹20 per build.)

✅ **You should see** at the end:

```
ID         CREATE_TIME  DURATION  SOURCE  IMAGES                                                  STATUS
1a2b3c...  ...          6M12S     ...     asia-south1-docker.pkg.dev/technova-hr-48213/...:v1     SUCCESS
```

## Step 8: Save the Gemini key in Secret Manager

```powershell
$GEMINI_KEY = Read-Host "Paste your Gemini API key"
$GEMINI_KEY | Out-File -NoNewline -Encoding ascii key.tmp
gcloud secrets create gemini-key --data-file=key.tmp
Remove-Item key.tmp
```

`Read-Host` asks you to paste the key, so it's **not** saved in your command history. The temporary file is deleted right after.

Allow Cloud Run to read the secret:

```powershell
$NUMBER = gcloud projects describe $PROJECT --format="value(projectNumber)"
gcloud secrets add-iam-policy-binding gemini-key `
  --member="serviceAccount:$NUMBER-compute@developer.gserviceaccount.com" `
  --role="roles/secretmanager.secretAccessor"
```

> Cloud Run runs your app as the project's **default service account** (`...-compute@developer.gserviceaccount.com`). This gives it permission to read **only** this secret.

## Step 9: Start the app on Cloud Run

One command over several lines (the `` ` `` at the end means "continues on the next line"):

```powershell
gcloud run deploy $APP --image "${IMAGE}:v1" --region $REGION `
  --port 8501 --cpu 1 --memory 2Gi `
  --min-instances 0 --max-instances 1 `
  --timeout 3600 --session-affinity `
  --allow-unauthenticated `
  --set-secrets "GEMINI_API_KEY=gemini-key:latest"
```

| Part | Meaning |
|---|---|
| `--port 8501` | Streamlit listens on 8501 |
| `--cpu 1 --memory 2Gi` | The **cheapest** size that fits the 2 small models and the database |
| `--min-instances 0` | **Sleeps when nobody uses it = ₹0 while idle.** The first visitor after a quiet time waits 30–60 seconds |
| `--max-instances 1` | Exactly 1 copy: Streamlit keeps each chat in memory |
| `--timeout 3600` | A browser tab can stay connected for up to 1 hour (Streamlit keeps a live connection) |
| `--session-affinity` | Each visitor stays on the same copy |
| `--allow-unauthenticated` | Anyone with the link can open it (fine: dummy data) |
| `--set-secrets "GEMINI_API_KEY=gemini-key:latest"` | The app gets the key from Secret Manager, the same way as from `.env` |

✅ **You should see** at the end:

```
Service [technova-hr] revision [technova-hr-00001-abc] has been deployed and is serving 100 percent of traffic.
Service URL: https://technova-hr-xxxxxxxxxx.asia-south1.run.app
```

## Step 10: Open your link 🎉

Open the **Service URL**. **The first visit takes about 30–60 seconds** (the models load once); after that, answers take 5–10 seconds.

> 💡 Open the link yourself **10 minutes before a meeting**, so the models are loaded.

---

## Update the app (new version)

Change the code, test it on your laptop, then:

```powershell
cd $HOME\Desktop\Tech_Nova_Solutions
gcloud builds submit --tag "${IMAGE}:v2" .
gcloud run deploy $APP --image "${IMAGE}:v2" --region $REGION
```

The second command keeps all other settings. Bug in `v2`? Deploy `v1` again the same way.

## See what's happening (logs)

```powershell
gcloud run services logs read $APP --region $REGION --limit 50
```

Or in the browser: https://console.cloud.google.com/run → your service → **Logs** / **Metrics** / **Revisions**.

## Costs: pause and delete

This guide uses the **cheapest settings**: the free build machine, 1 CPU and 2 GB, and `--min-instances 0` (the app sleeps when nobody uses it). You pay only while someone is using it, and a demo usually fits in Cloud Run's free monthly allowance. Storing the container costs about ₹20–30 a month.

**If the app crashes** with `Memory limit exceeded` in the logs, give it more memory (this costs a bit more):

```powershell
gcloud run services update $APP --region $REGION --memory 4Gi
```

**Set a budget alert:** Billing → Budgets & caps → Create budget → ₹500. Google emails you if spending gets close.

**Delete everything** when you're done (the project is shut down; it can't be undone after 30 days):

```powershell
gcloud projects delete $PROJECT
```

---

## Common errors

| You see | Why | Fix |
|---|---|---|
| `gcloud: The term 'gcloud' is not recognized` | Just installed | Close and reopen VS Code |
| `Billing account for project ... is not found` | Billing not linked | Step 4: link billing in the browser |
| `The project ID you specified is already in use` | Project ids are unique worldwide | Run the `$PROJECT = ...` line again |
| `PERMISSION_DENIED` during `gcloud builds submit` | The build's service account lacks rights (new projects in some organisations) | Console → IAM → give `NUMBER-compute@developer.gserviceaccount.com` the roles **Cloud Build Service Account** and **Artifact Registry Writer** |
| `Permission denied on secret` when deploying | Step 8's second part was skipped | Run the `add-iam-policy-binding` command |
| The page says "The assistant could not start" | Usually the key is missing | Check Step 8 and the `--set-secrets` line |
| "The assistant has reached today's usage limit" | Gemini free limit | Turn on billing for the Gemini key (Step 1 tip) |
| `Memory limit exceeded` in the logs | Not enough memory | Deploy again with `--memory 8Gi` |
| You closed the terminal halfway | The `$...` names are gone | Run Step 4's first block again, but set `$PROJECT = "the id you wrote down"`, then `gcloud config set project $PROJECT` |

---

## Checklist

- [ ] Billing linked to the project
- [ ] Container built (`STATUS SUCCESS`)
- [ ] Secret created and Cloud Run allowed to read it
- [ ] `Service URL` opens the app; the first question gets an answer with sources
- [ ] Gemini key with billing on, before the business demo
- [ ] Paused (`--min-instances 0`) when not demoing

## What is NOT handled yet

| Not yet | How (later) |
|---|---|
| Login (only for real data) | **Identity-Aware Proxy** (IAP), or remove `--allow-unauthenticated` |
| 👍/👎 are lost when the app restarts | Save them to **Firestore** or **Cloud Storage** |
| Automatic deploys | **Cloud Build triggers** from GitHub: build + deploy on every push |
| Your own web address | Cloud Run → **Domain mappings** |
