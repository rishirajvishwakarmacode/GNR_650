from huggingface_hub import HfApi
import os
 

token = "some random huggingface token"
current_directory = os.path.dirname(os.path.abspath(__file__))

api = HfApi()

api.upload_file(
    path_or_fileobj=os.path.join(current_directory, "base_training/run_05/best.npz"),
    path_in_repo="best_512_6.npz",
    repo_id="RishirajVishwakarma/GNR_650_assignment_1_model_1",
    repo_type="model",
    token=token,
)
