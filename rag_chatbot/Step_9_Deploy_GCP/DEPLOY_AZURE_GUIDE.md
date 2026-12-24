# Step 9: Show It to the Business: a Production UI on Azure (Step by Step)

## Where are we?

```
Step 1-4  documents → chunks → embeddings → database     ✅
Step 5-6  retriever + chatbot (v3)                        ✅
Step 7-8  evaluation + developer app                      ✅
Step 9    business app + put it online on Azure           ← you are here
```

The Step 8 app is a **developer tool**: settings, evaluation runs, scores. The business doesn't need that. In this step we:

1. Run a **clean business app** (the same chatbot, a nicer screen)
2. Put it in a **container** (Docker)
3. Put the container **online** on **Azure Container Apps**, with a link anyone can open

```
Your laptop ──upload code──► Azure Container Registry ──► Azure Container App ──► https://technova-hr....azurecontainerapps.io
               (30 MB)        builds + stores the box       runs the box             the link for the business
```

> The TechNova data is **dummy data**, so a public link is fine. Only the **Gemini key** must stay secret.

---

## The files (already in the project)

| File | What it does |
|---|---|
| `rag_chatbot/Step_9_Deploy_Azure/business_app.py` | The business app: 💬 Ask HR · 📊 Quality report · ⚙️ How it works |
| `rag_chatbot/Step_9_Deploy_Azure/.streamlit/config.toml` | Colours, hides the developer menu |
| `rag_chatbot/Step_9_Deploy_Azure/requirements.txt` | The libraries, with exact versions |
| `rag_chatbot/Step_9_Deploy_Azure/download_models.py` | Puts the 2 models **inside** the container |
| `Dockerfile` (project folder) | The recipe for the container |
| `.dockerignore` (project folder) | Which files go in. Only what the app needs: **never `.env`** |

The business app uses the **same chatbot** as Step 8 (`rag_engine.py` → `retriever_v3.py` + `chatbot_v3.py`). Nothing is copied.

---

## Part A: Try the business app on your laptop

```powershell
cd $HOME\Desktop\Tech_Nova_Solutions\rag_chatbot\Step_9_Deploy_Azure
..\..\ragenv\Scripts\streamlit.exe run business_app.py
```

**You should see:**

```
  You can now view your Streamlit app in your browser.
  Local URL: http://localhost:8501
```

Open the link. What's on the screen:

| Part | What it shows |
|---|---|
| Blue banner | "TechNova HR Assistant" + one line about what it does |
| 4 tiles | Policy documents **17** · Searchable passages **1,965** · Correct in testing **84%** · Answer time |
| Example buttons | 2 questions each for Leave, Salary, Holidays, Exit: one click asks them |
| Answer | The answer + **source chips** (📄 Leave Policy · 4.1 Casual Leave · page 11) + "Read the policy text" |
| 👍 / 👎 | Saved to `feedback.jsonl` |
| Sidebar: 🔧 Behind the scenes | Shows the planned searches and the scores (for technical viewers) |
| 📊 Quality report | The last evaluation (from Step 8) in business words |
| ⚙️ How it works | RAG in 4 simple steps + the technology |

> The "Correct in testing" number comes from `Step_8_Streamlit_App/eval_results_v3_eval_set.json`. Run a bigger evaluation in the Step 8 app to update it.

---

## Part B: What is a container? (read once)

A **container** is a box with everything inside: Linux, Python, the libraries, the 2 models, the database and your app. It runs **the same everywhere**: your laptop, Azure, a colleague's laptop. No "it works on my machine" problems.

What the `Dockerfile` does, step by step:

| Line(s) | In simple words |
|---|---|
| `FROM python:3.12-slim` | Start from a small Linux with Python 3.12 |
| `useradd appuser` | Run as a normal user, not "root" (safer: industry standard) |
| `pip install torch ... /whl/cpu` | The **CPU-only** torch: 5x smaller, we don't need a graphics card |
| `pip install -r requirements.txt` | The other libraries, exact versions |
| `RUN python download_models.py` | Download bge-small + the re-ranker **now**, while building |
| `ENV HF_HUB_OFFLINE=1` | When running, never try to download (no hangs) |
| `COPY . .` | Copy the app, the chatbot code and the database (`.dockerignore` decides what) |
| `HEALTHCHECK` | Azure can ask "are you alive?" |
| `CMD streamlit run business_app.py ...` | Start the app on port 8501 |

### Optional: build it on your laptop

Only on a **fast network** (home Wi-Fi or a phone hotspot). On the office network the downloads time out. **You can skip this:** Azure builds it for you in Part C.

```powershell
cd $HOME\Desktop\Tech_Nova_Solutions
docker build -t technova-hr:v1 .
docker run -p 8501:8501 --env-file .env technova-hr:v1
```

Open http://localhost:8501. Stop it with `Ctrl + C`.

---

## Part C: Put it on Azure

### C1. Things you need (one time)

1. **An Azure account**: https://azure.microsoft.com/free (new accounts get free credits), or your company's Azure subscription.
2. **Azure CLI** (Azure commands in the terminal). In PowerShell:
   ```powershell
   winget install --exact --id Microsoft.AzureCLI
   ```
   **Close and reopen VS Code**, then check:
   ```powershell
   az --version
   ```
3. **A Gemini key with billing turned on** (recommended for the business demo). The free key stops after 500 calls a day: you don't want that in the meeting.

### C2. Log in and prepare Azure (one time)

```powershell
az login
```

A browser opens: log in with your Azure account. If you have several subscriptions, pick the right one:

```powershell
az account show --query name -o tsv
```

Add the Container Apps tools and switch on the Azure services we use:

```powershell
az extension add --name containerapp --upgrade
az provider register --namespace Microsoft.App
az provider register --namespace Microsoft.OperationalInsights
az provider register --namespace Microsoft.ContainerRegistry
```

### C3. Choose the names

Run this in the **same** PowerShell window you use for all next steps:

```powershell
$RG       = "rg-technova-hr"                              # resource group = a folder for everything
$LOCATION = "centralindia"                                # the Azure data centre
$ACR      = "technovahr" + (Get-Random -Maximum 99999)    # registry name: must be unique in all of Azure
$ENV_NAME = "technova-env"                                # the environment the app runs in
$APP      = "technova-hr"                                 # the app's name
$ACR                                                      # prints the registry name
```

> ✍️ **Write down the registry name** it prints (for example `technovahr48213`). If you close the window, set it again with `$ACR = "technovahr48213"`.

### C4. Create a resource group (a folder for everything)

```powershell
az group create --name $RG --location $LOCATION
```

**You should see** something like `"provisioningState": "Succeeded"`.

> Why a resource group? Everything for this project lives in it. At the end, deleting the group deletes **everything**, so nothing keeps costing money.

### C5. Create a container registry and build the container in the cloud

The **registry** is a private store for your containers.

```powershell
az acr create --resource-group $RG --name $ACR --sku Basic
```

Now build. **Run it from the project folder** (where the `Dockerfile` is):

```powershell
cd $HOME\Desktop\Tech_Nova_Solutions
az acr build --registry $ACR --image technova-hr:v1 .
```

**What happens:** your laptop uploads the allowed files (about 30 MB). Azure downloads Python, torch and the models on **its** fast network, and builds the box. It takes **about 5–10 minutes**. **You should see** at the end:

```
Run ID: ca1 was successful after 6m12s
```

> ❌ `TasksOperationsNotAllowed`? Some free-trial accounts can't build in the cloud. Build on your laptop instead (on a fast network) and upload it:
> ```powershell
> docker build -t "$ACR.azurecr.io/technova-hr:v1" .
> az acr login --name $ACR
> docker push "$ACR.azurecr.io/technova-hr:v1"
> ```

### C6. Create the environment (one time)

The **environment** is the place where your Container Apps run (network + logs).

```powershell
az containerapp env create --name $ENV_NAME --resource-group $RG --location $LOCATION
```

This takes 2–3 minutes.

### C7. Start the app, with the Gemini key as a secret

First, put your key in a variable. It asks you to paste it, so the key is **not** saved in your command history:

```powershell
$GEMINI_KEY = Read-Host "Paste your Gemini API key"
```

Now create the app (one command over several lines: the `` ` `` at the end of a line means "continues on the next line"):

```powershell
az containerapp create --name $APP --resource-group $RG --environment $ENV_NAME `
  --image "$ACR.azurecr.io/technova-hr:v1" `
  --registry-server "$ACR.azurecr.io" --registry-identity system `
  --target-port 8501 --ingress external `
  --cpu 2 --memory 4Gi --min-replicas 1 --max-replicas 1 `
  --secrets "gemini-key=$GEMINI_KEY" `
  --env-vars "GEMINI_API_KEY=secretref:gemini-key"
```

| Part | Meaning |
|---|---|
| `--registry-identity system` | The app gets its own Azure identity to read from your registry: **no passwords** |
| `--target-port 8501` | Streamlit listens on 8501 |
| `--ingress external` | Reachable from the internet (a public https link) |
| `--cpu 2 --memory 4Gi` | Enough for the 2 models and the database |
| `--min-replicas 1` | Always 1 copy running: nobody waits for a cold start |
| `--max-replicas 1` | Exactly 1 copy: Streamlit keeps each chat in memory, so 1 copy keeps it simple |
| `--secrets "gemini-key=..."` | Azure stores the key **secretly** |
| `GEMINI_API_KEY=secretref:gemini-key` | The app reads the key the same way as from `.env` |

### C8. Open your link 🎉

```powershell
az containerapp show --name $APP --resource-group $RG --query properties.configuration.ingress.fqdn -o tsv
```

**You should see** something like:

```
technova-hr.happyhill-1a2b3c4d.centralindia.azurecontainerapps.io
```

Put `https://` in front and open it in the browser. **The first visit takes about 30–60 seconds** (the models load once). After that, answers take 5–10 seconds.

> 💡 Open the link yourself **once before the meeting**, so the models are already loaded.

---

## Part D: Change something and update the app

1. Change the code (for example `business_app.py`) and test it on your laptop (Part A).
2. Build a **new version** (`v2`) in the cloud, from the project folder:
   ```powershell
   az acr build --registry $ACR --image technova-hr:v2 .
   ```
3. Tell the app to use it:
   ```powershell
   az containerapp update --name $APP --resource-group $RG --image "$ACR.azurecr.io/technova-hr:v2"
   ```

> Why `v1`, `v2`, ...? If `v2` has a bug, go back in one command: `--image ...technova-hr:v1`.

---

## Part E: See what's happening (logs)

```powershell
az containerapp logs show --name $APP --resource-group $RG --follow
```

You see what the app prints, for example `Gemini is busy, planning again in 10 seconds...`. Stop with `Ctrl + C`.

In the **Azure Portal** (https://portal.azure.com) → your Container App:

| Menu | What you see |
|---|---|
| Overview | The link, running or not |
| Metrics | Requests, CPU, memory |
| Log stream | The live logs (like the command above) |
| Revisions and replicas | Each version, and a **Restart** button |

---

## Part F: Costs: pause and delete

You pay mainly for the app while it runs (2 CPU, 4 GB) and a small amount for the registry. Check the price for your region in the **Azure Pricing Calculator** (Container Apps + Container Registry). The Gemini calls are paid separately to Google.

**Pause between demos** (scale to zero: no visitors = almost no cost, but the first visitor waits about a minute):

```powershell
az containerapp update --name $APP --resource-group $RG --min-replicas 0
```

**Before a demo**, set it back to 1:

```powershell
az containerapp update --name $APP --resource-group $RG --min-replicas 1
```

**Delete everything** when you're done (it can't be undone):

```powershell
az group delete --name $RG --yes
```

---

## Before the business meeting: checklist

- [ ] The Gemini key has **billing on** (no daily limit in the meeting)
- [ ] You opened the link **10 minutes before**, so the models are loaded
- [ ] `--min-replicas 1` (not paused)
- [ ] You practised the demo questions (the example buttons are a good script)
- [ ] The Quality report shows a recent run (ideally all 100 questions)
- [ ] A 2-minute screen recording as a backup, in case the internet fails

---

## Common errors

| You see | Why | Fix |
|---|---|---|
| `az: The term 'az' is not recognized` | The CLI was just installed | Close and reopen VS Code |
| `TasksOperationsNotAllowed` (in C5) | Free trial can't build in the cloud | Build on your laptop and `docker push` (box in C5) |
| `The registry name ... is already in use` | Registry names are unique in all of Azure | Run the `$ACR = ...` line again (new random number) |
| The page says "The assistant could not start" | Usually the key is missing | Check the secret: `az containerapp secret list --name $APP --resource-group $RG` |
| "The assistant has reached today's usage limit" | The Gemini daily limit (free key) | Turn on billing in Google AI Studio |
| The page loads forever on the first visit | The models are loading (30–60 s) | Wait, then refresh |
| Changed the Gemini key | The app reads it at start | `az containerapp secret set --name $APP --resource-group $RG --secrets "gemini-key=NEW_KEY"`, then Portal → Revisions and replicas → **Restart** |
| `docker build` times out on the office network | Big downloads (torch, models) | Use `az acr build` (cloud), or a faster network |

---

## What is NOT handled yet

| Not yet | Why it matters | How (later) |
|---|---|---|
| Login | Fine for dummy data. Real HR data needs it | Portal → your app → **Authentication** → Add **Microsoft** login (no code) |
| 👍/👎 are kept only until the app restarts | `feedback.jsonl` lives inside the container | Save to Azure Table Storage or Blob Storage |
| Automatic deploys | Today you run 2 commands per update | GitHub Actions: test → build → deploy on every push |
| Your own web address | `...azurecontainerapps.io` is long | Portal → **Custom domains** (for example `hr.technova.com`) |
| More users at once | 1 copy handles a demo and a pilot | More replicas + **sticky sessions** (each user stays on one copy) |

---

## Glossary

| Word | Meaning |
|---|---|
| **Container** | A box with the app and everything it needs. Runs the same everywhere |
| **Image** | The saved box (`technova-hr:v1`). A container is a running image |
| **Dockerfile** | The recipe to build the image |
| **Registry (ACR)** | A private store for your images in Azure |
| **Container App** | The Azure service that runs your image and gives it a link |
| **Environment** | The space where Container Apps run (network + logs) |
| **Resource group** | A folder in Azure. Delete it = delete everything inside |
| **Ingress** | The door from the internet to your app (`external` = public link) |
| **Replica** | One running copy of your app |
| **Secret** | A value (like the Gemini key) that Azure stores safely and never shows in logs |
| **Revision** | A version of your Container App. Each update makes a new one |
| **Scale to zero** | No visitors → no running copy → almost no cost |
