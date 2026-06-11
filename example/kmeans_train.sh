mkdir -p ./experiment

# Root directory of audios on which K-means model is trained.
AUDIO_PATH=path/to/LibriSpeech/train/train-clean-100
KMEANS_PATH=./experiment/kmeans/LibriSpeech

# For the main experiment with fixed boundaries, specify fixed_N,
# where N in {20,40,80,120,160,200,240,280}.
SETTING=fixed_40

# Number of clusters of K-means. You can set arbitrary values.
# For reproducing, use K in {128,256,512,1024,2048,4096,8192,16384}.
K=128

# Make sure to use GPU
poetry run python speechlm/kmeans.py train \
    --setting $SETTING \
	--audio_path $AUDIO_PATH \
	--kmeans_path $KMEANS_PATH \
    --K $K \
	--batch_size 1 \
    --extension wav

# To use variable boundary, specify the boundary path and appropriate setting.
# SETTING=syllable
# BOUNDARY_PATH=path/to/boundaries.tsv
# --boundary_path $BOUNDARY_PATH