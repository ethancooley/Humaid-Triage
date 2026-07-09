# HumAID Triage Console

A confidence-calibrated disaster tweet classifier with a human-in-the-loop
triage interface. Paste a disaster-related tweet and get back a predicted
humanitarian category, a calibrated confidence score, and a clear
auto-route-vs-human-review verdict based on an adjustable confidence
threshold.

Built for AIPI 540 (Duke University). Full training pipeline, experiments,
and write-up: see the [main project repository](#) *(add your GitHub link
here once pushed)*.

**This is a research prototype, not an operational emergency response
tool.**

## Model

Fine-tuned DistilBERT on [HumAID](https://crisisnlp.qcri.org/humaid_dataset)
(Alam et al., ICWSM 2021), with temperature-scaling calibration
(T = 1.115) following Guo et al. (2017).

## Deployment notes (for setup, not shown on the live app page)

**Deployed on [Render](https://render.com)**, not Hugging Face Spaces — HF's Docker SDK tier
started requiring payment (an unannounced change as of this writing), while
Render's free tier supports Docker web services with no credit card
required. The existing `Dockerfile` works as-is, no changes needed.

**Known tradeoff:** Render's free tier spins the service down after 15
minutes of inactivity, with a 30-50 second cold start on the next request.
Wake it up a minute or two before a live demo/pitch rather than assuming
instant response.

To deploy:

1. Push this `app/` folder (or the whole repo) to a GitHub repository.
2. At [render.com](https://render.com), create a new **Web Service**, connect
   your GitHub repo, and point it at this `app/` directory as the root
   (Render auto-detects the `Dockerfile`).
3. Set the same environment variables the Dockerfile defines by default
   (`MODEL_SOURCE=local`, `MODEL_PATH=./model_files`, `TEMPERATURE=1.115`) —
   only needed if you want to override them; the Dockerfile's defaults work
   without any manual configuration.
4. **Provide the trained model** — two options:
   - **Option A (simplest): bundle it locally.** Copy your trained
     `models/distilbert_humaid/` contents into `app/model_files/` before
     pushing. DistilBERT is ~268MB, so you'll need `git lfs` for the repo
     push:
     ```bash
     cd app
     git lfs install
     git lfs track "model_files/*.safetensors"
     cp -r ../models/distilbert_humaid/* model_files/
     git add . && git commit -m "add trained model" && git push
     ```
   - **Option B (cleaner): push the model to its own HF Model repo**, then
     point the app at it instead of bundling — this avoids git-lfs and
     large repo sizes entirely:
     ```bash
     # from a Python shell, after training:
     from huggingface_hub import HfApi
     model.push_to_hub("your-username/humaid-distilbert-triage")
     tokenizer.push_to_hub("your-username/humaid-distilbert-triage")
     ```
     Then set Render's environment variables (Dashboard → Environment):
     `MODEL_SOURCE=hub`, `MODEL_PATH=your-username/humaid-distilbert-triage`
5. Render builds and deploys automatically on push. Confirm the public URL
   works, and per the rubric, confirm it stays live for at least a week
   after submission (Render's free tier doesn't expire on its own, it just
   cold-starts — no action needed to keep it "live," just reachable).
