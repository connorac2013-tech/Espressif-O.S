ESP Chat LM (14M params, byte-level, int8 export for the ESP32-P4)

1. Double-click run_training.bat  (first run installs PyTorch with CUDA for your RTX GPU).
2. It downloads 200 MB of TinyStories, pretrains, then chat-tunes on guff_qa_dataset.jsonl + ai_actions_dataset.jsonl (run make_actions_dataset.py to regenerate the actions file).
   Quick test run:  run_training.bat --pretrain-steps 300 --chat-steps 200
3. Result: esp_chat_14m.espl  -> put it in your GitHub repo; the P4 downloads it into PSRAM.
Knowledge limit: it only knows what is in the Q&A file (about 95 unique pairs) plus simple story English.
