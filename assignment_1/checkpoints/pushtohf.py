from huggingface_hub import HfApi
import os
 

token = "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"
current_directory = os.path.dirname(os.path.abspath(__file__))

api = HfApi()

api.upload_file(
    path_or_fileobj=os.path.join(current_directory, "base_training/run_08_fused_run/best.npz"),
    path_in_repo="best_384_6_fused.npz",
    repo_id="RishirajVishwakarma/GNR_650_assignment_1_model_1",
    repo_type="model",
    token=token,
)
