import gradio as gr
import ctranslate2
import transformers
import os

MODEL_DIR = "models/ct2-mbart-transliteration"
TOKENIZER_DIR = "models/mbart-transliteration" # Original model dir for tokenizer

# Check if optimized model exists, else fallback or warn
if not os.path.exists(MODEL_DIR):
    print("Warning: CT2 Model not found. Please run src/optimize.py")

# Load Global resources
try:
    translator = ctranslate2.Translator(MODEL_DIR)
    tokenizer = transformers.MBart50TokenizerFast.from_pretrained(TOKENIZER_DIR)
    tokenizer.src_lang = "en_XX"
except Exception as e:
    print(f"Error loading model: {e}")
    translator = None
    tokenizer = None

LANG_CODES = {
    "Hindi": "hi_IN",
    "Bengali": "bn_IN",
    "Tamil": "ta_IN"
}

def transliterate(text, target_language):
    if not translator or not text:
        return "Model not loaded or empty input."
    
    target_code = LANG_CODES.get(target_language)
    if not target_code:
        return "Invalid Language"

    # Tokenize
    source = tokenizer.convert_ids_to_tokens(tokenizer.encode(text))
    
    # Translate
    results = translator.translate_batch(
        [source],
        target_prefix=[[target_code]]
    )
    
    # Decode
    target = results[0].hypotheses[0]
    return tokenizer.decode(tokenizer.convert_tokens_to_ids(target), skip_special_tokens=True)

def create_demo():
    with gr.Blocks() as demo:
        gr.Markdown("# Multilingual Transliteration Model")
        gr.Markdown("Transliterate English text to Hindi, Bengali, or Tamil.")
        
        with gr.Row():
            input_text = gr.Textbox(label="Input Text (English/Roman)", placeholder="e.g. Namaste")
            target_lang = gr.Dropdown(choices=["Hindi", "Bengali", "Tamil"], value="Hindi", label="Target Language")
        
        output_text = gr.Textbox(label="Transliterated Output")
        
        btn = gr.Button("Transliterate")
        btn.click(fn=transliterate, inputs=[input_text, target_lang], outputs=output_text)
        
        gr.Examples(
            examples=[
                ["Namaste", "Hindi"],
                ["Kemon achen", "Bengali"],
                ["Vanakkam", "Tamil"]
            ],
            inputs=[input_text, target_lang]
        )
        
    return demo

if __name__ == "__main__":
    demo = create_demo()
    demo.launch()
