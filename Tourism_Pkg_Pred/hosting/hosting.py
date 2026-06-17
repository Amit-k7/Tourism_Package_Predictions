from huggingface_hub import HfApi, create_repo
from huggingface_hub.utils import RepositoryNotFoundError
import os

api = HfApi(token=os.getenv("HF_TOKEN"))

repo_id = "AmitK7/Tourism-Pkg-Prediction"
repo_type = "space"
# Upload the deployment folder to the Hugging Face Space
api.upload_folder(
    folder_path="Tourism_Pkg_Pred/deployment",     # the local folder containing your files
    repo_id=repo_id,          # the target repo
    repo_type=repo_type,                      # dataset, model, or space
    path_in_repo="",                          # optional: subfolder path inside the repo
)
print(f"Deployment folder uploaded to Hugging Face Space: {repo_id}")
