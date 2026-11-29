# RoadVision AI
Academic road damage detection dashboard using custom YOLO weights.

1. Add your own trusted trained `best.pt` to this folder. Do not use arbitrary untrusted PyTorch checkpoints.
2. Upload these files to a GitHub repository. GitHub browser uploads are limited to 25 MiB per file; larger weights may require another supported upload method. GitHub blocks ordinary files over 100 MiB.
3. Deploy on Streamlit Community Cloud with branch `main` and entry point `app.py`.
4. Test with public road images and compare against your notebook outputs.

Local: `pip install -r requirements.txt` then `streamlit run app.py`.

The model is not included. CPU memory, dependency compatibility and model loading must be verified on the host. No road safety or accuracy guarantees. Class labels come directly from your checkpoint.
