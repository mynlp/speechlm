# Root directory of audios to infer units
AUDIO_PATH=path/to/LibriSpeech/train

# Root directory of kmeans model to be used for inference
KMEANS_PATH=./experiment/kmeans/LibriSpeech

# Output directory to save inferred units
UNITS_PATH=./experiment/units/LibriSpeech

SETTING=fixed_40
K=128

# Make sure to use GPU
poetry run python speechlm/kmeans.py \
    inference --setting $SETTING \
    --audio_path $AUDIO_PATH \
    --kmeans_path $KMEANS_PATH \
    --units_path $UNITS_PATH \
    --K $K --batch_size 1
