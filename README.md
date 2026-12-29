# Crowd Safety Dashboard

This local Gradio app compares person-detection checkpoints on the same image.

For an existing installation, extract this ZIP into the folder that already contains **Open_Dashboard.cmd** and replace the app files. Keep the **data** folder to retain your models, training settings and density cutoffs.

## Open in VS Code

1. Extract the ZIP into a writable folder. Open that folder in VS Code with **File → Open Folder**.
2. Select your Python interpreter with **Python: Select Interpreter**. Use the environment where your PyTorch and Ultralytics are installed if available.
3. In the VS Code terminal, run:

       python -m pip install -r requirements.txt
       python app.py

The browser opens automatically. If needed, visit http://127.0.0.1:7861. The terminal prints the admin code. After setup, you can also double-click **Open_Dashboard.cmd**. The F5 configuration uses the VS Code Python Debugger extension.

The dashboard uses CUDA when PyTorch detects it and processes the selected detectors one at a time. Run **python app.py --device cpu** to force CPU or **python app.py --port 7862** if the default port is taken.

Analysis uses a separate inference process. If that process stops unexpectedly in automatic device mode, the dashboard retries the analysis on CPU. Worker diagnostics are written to **data/analysis.log**.

## Add or replace models

1. Open **Manage Models** and enter the code printed in the terminal.
2. Add a display name, pick the architecture and choose **Original** or **Fine-tuned**.
3. Upload your trained **.pt** checkpoint. Fill in any known training settings, including learning rate, batch size, and training image size, then select **Save model**.
4. Select an existing model from **Action** to update its metadata or replace the checkpoint. Add original and fine-tuned checkpoints as separate entries to compare them.
5. To remove a model, select it from **Action**, then choose **Delete model** and confirm **Delete checkpoint**. This removes the dashboard's stored copy.

Use trusted Ultralytics detection checkpoints. PyTorch checkpoints can execute Python code when loaded. The app includes this project's custom Swin classes. Checkpoints trained with other custom architectures may need their original Python modules.

Model files and settings are stored under **data**. Keep that folder if you move or upgrade the app. The dashboard starts with an empty catalog.

## Compare models

Upload a crowd image in **Analyse Image**, select one or more checkpoints, and select **Analyse image**. The dashboard shows counts and bounding boxes as models finish, then produces shared-scale density heatmaps. Use **Result to view** to switch models and **Detailed** to compare count changes, confidence, inference time and training settings. All selected models use the same inference settings for a run.

Enter your reference dataset's **P33** and **P66** count percentiles in **Manage Models**. Up to P33 is Low, above P33 through P66 is Medium, and above P66 is High. A heatmap shows where the retained person detections cluster in the image.
