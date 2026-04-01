# 1. Create venv
python3.12 -m venv venv_lerobot && source venv_lerobot/bin/activate

# 2. Install correct ffmpeg
sudo apt update && sudo apt upgrade -y
sudo add-apt-repository ppa:ubuntuhandbook1/ffmpeg7
sudo apt update
sudo apt install ffmpeg -y && \

# 3. Install lerobot
pip install lerobot[reachy2] && \

# 4. Run our scripts
python -m lerobot.datasets.v30.convert_dataset_v21_to_v30 \
  --repo-id=pollen-robotics/pick_and_place_bottle --push-to-hub=false

ls ~/.cache/huggingface/lerobot/pollen-robotics/
ls ~/.cache/huggingface/lerobot/pollen-robotics/pick_and_place_bottle/meta

lerobot-train \
  --dataset.repo_id=pollen-robotics/pick_and_place_bottle \
  --policy.type=act \
  --job_name=reachy2_lerobot_act \
  --wandb.enable=false \
  --policy.device=cuda \
  --policy.push_to_hub=false