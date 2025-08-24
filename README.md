# 🐮 Termipals

Add some joy to your terminal with friendly ASCII art animals! Termipals uses a flexible LLM backend (defaulting to a small local model, with support for Ollama) to generate unique ASCII art animals on demand.

## 🚀 Features

- Generate unique ASCII art animals.
- Flexible LLM backend: Supports local models via Hugging Face Transformers, remote models via the Hugging Face Inference API, and local models via Ollama.
- **Zero-download option**: Use the Hugging Face Inference API to generate art without downloading any models.
- Save and reuse generated art.
- Display random animals.
- Inject animals into files.
- List available animals.
- Lightweight and aims to be fast.

## 📦 Installation

### Prerequisites
- Git
- Python 3.8+
- [uv](https://github.com/astral-sh/uv): A fast Python installer and resolver.
  If you don't have `uv` installed, you can install it via pip:
  ```bash
  pip install uv
  ```
  Or, for other installation methods, see the [official uv installation guide](https://astral.sh/uv/install.sh).

### Installation Steps

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/yourusername/termipals.git # Replace with the actual URL if different
    cd termipals
    ```

2.  **Create and activate a virtual environment using `uv`**:
    ```bash
    uv venv
    source .venv/bin/activate  # On Windows, use: .venv\Scripts\activate
    ```
    *(This creates a virtual environment in the `.venv` directory and activates it.)*

3.  **Install the package and its dependencies using `uv`**:
    ```bash
    uv pip install -e .
    ```
    *(This will install Termipals in editable mode along with all necessary dependencies like `transformers`, `torch`, `requests`, and `protobuf` as defined in `setup.py`.)*

The first time you run a generation command with the default local Hugging Face provider, it will download the model (e.g., `distilgpt2`, approx. 300-400MB) to a cache directory (typically `~/.cache/termipals/models/`).

## ⚙️ LLM Configuration

Termipals offers a flexible architecture that lets you choose how you want to generate art. You can use a powerful remote API without any model downloads, or run models locally for offline use.

The provider is selected based on the `TERMI_PROVIDER` environment variable.
- `huggingface_inference`: **(Recommended for ease of use)** Uses the Hugging Face Inference API. Requires an API token but no local model download.
- `ollama`: Uses a model served by a local Ollama instance. Requires Ollama to be running.
- `local` (or `huggingface`): Downloads and runs a model locally using Hugging Face Transformers. Requires `torch` and `transformers`.

If `TERMI_PROVIDER` is not set, Termipals will first check for a running Ollama instance. If one isn't found, it will fall back to the `local` provider.

### Environment Variables

You can control Termipals' LLM behavior using the following environment variables. You can set them in your shell or place them in a `.env` file in the project root.

| Variable                     | Description                                                                                                | Default Value                               |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------- | ------------------------------------------- |
| `TERMI_PROVIDER`             | `huggingface_inference`, `ollama`, or `local` (`huggingface`).                                             | (empty, for auto-detect)                    |
| `HF_TOKEN`                   | Your Hugging Face API token. **Required** for the `huggingface_inference` provider.                        | (none)                                      |
| `HF_INFERENCE_MODEL_ID`      | The model to use with the Hugging Face Inference API.                                                      | `mistralai/Mistral-7B-Instruct-v0.2`        |
| `HUGGINGFACE_MODEL_ID`       | The model ID to use when `TERMI_PROVIDER` is `local`.                                                      | `distilgpt2`                                |
| `HUGGINGFACE_MODEL_REVISION` | The model revision (branch, tag, commit hash) for the `local` provider.                                    | `main`                                      |
| `OLLAMA_HOST`                | The host address for your Ollama server.                                                                   | `http://localhost:11434`                    |
| `OLLAMA_MODEL`               | The model name to use with Ollama (must be pulled first).                                                  | `llama2:7b`                                 |
| `OLLAMA_TEMPERATURE`         | Sets the temperature for Ollama generation (float, e.g., `0.7`).                                           | `0.7`                                       |
| `TERMI_CONNECTION_TIMEOUT`   | Timeout in seconds for establishing connections.                                                           | `5`                                         |
| `TERMI_REQUEST_TIMEOUT`      | Timeout in seconds for the entire LLM request.                                                             | `60`                                        |

**Example `.env` file**:
```env
# Example .env file for Termipals

# -- Provider Selection --
# TERMI_PROVIDER=huggingface_inference
# TERMI_PROVIDER=ollama
# TERMI_PROVIDER=local

# -- Hugging Face Inference API Configuration --
# Required if TERMI_PROVIDER=huggingface_inference. Get a token from https://huggingface.co/settings/tokens
# HF_TOKEN=your_huggingface_write_token_here
# Optional: Specify a different model for the Inference API.
# HF_INFERENCE_MODEL_ID=mistralai/Mistral-7B-Instruct-v0.2

# -- Local Hugging Face Model Configuration --
# HUGGINGFACE_MODEL_ID=distilgpt2
# HUGGINGFACE_MODEL_REVISION=main

# -- Ollama Configuration --
# OLLAMA_HOST=http://127.0.0.1:11434
# OLLAMA_MODEL=mistral:7b # Make sure you have pulled this model, e.g., ollama pull mistral:7b
# OLLAMA_TEMPERATURE=0.6
```
*Note: Create a file named `.env` in the root of the project and add your configurations there. Termipals will automatically load it if `python-dotenv` is installed and `load_dotenv()` is called.*

### Using the Hugging Face Inference API

This is the easiest way to get started, as it requires no local model downloads.

1.  **Get a Hugging Face API Token**:
    - Go to `https://huggingface.co/settings/tokens` in your browser.
    - Create a new token, preferably with "Write" permissions to access a wider range of models.
2.  **Configure Termipals**:
    - Set the environment variables in a `.env` file or in your shell:
      ```bash
      export TERMI_PROVIDER=huggingface_inference
      export HF_TOKEN='your_hf_token_here'
      ```
    - You can now run `termipals --create ...` without needing to download any models.

### Using Ollama

To use Ollama with Termipals:
1.  **Install Ollama**: Visit [ollama.com](https://ollama.com) and follow the installation instructions for your operating system.
2.  **Ensure Ollama is running**: Typically, Ollama runs as a background service.
3.  **Pull a model**: Before Termipals can use an Ollama model, you need to pull it. For example, to pull `orca-mini`:
    ```bash
    ollama pull orca-mini
    ```
    Other models like `llama2:7b`, `mistral:7b`, or `codellama:7b` can also be used.
4.  **Configure Termipals**:
    *   **Auto-detection**: If Ollama is running on the default host (`http://localhost:11434`), Termipals should detect it automatically if `TERMI_PROVIDER` is not set.
    *   **Manual Configuration**: Set `TERMI_PROVIDER=ollama` in your environment or `.env` file. You can also specify `OLLAMA_HOST` and `OLLAMA_MODEL` if they differ from the defaults.

## 🎮 Usage

### Display an animal
```bash
# Show a random animal
termipals

# Show a specific animal (if previously generated and saved)
termipals cat
```

### Generate new art
```bash
# Generate ASCII art for a new animal (e.g., an elephant)
termipals --create elephant
```
*This will use the configured or auto-detected LLM provider.*

### List available animals
```bash
termipals -l
```

### Inject art into a file
```bash
# Add an animal to the top of a file
termipals cat myfile.txt
```

### Debug mode
```bash
# Enable debug output, useful for seeing provider selection and generation details
termipals --debug --create unicorn
```

## 📁 Project Structure

```
termipals/
├── .env.example         # Example environment file
├── llm/                 # (No longer for models, cache is ~/.cache/termipals/models/)
├── termipals/
│   ├── __init__.py
│   ├── llm_provider.py  # LLM provider implementations (HuggingFace, Ollama)
│   ├── assets/
│   │   └── animals/     # Saved generated ASCII art
│   └── cli/
│       ├── __init__.py
│       └── main.py      # CLI implementation
├── README.md
├── setup.py
└── ... (other project files)
```
*Note: The primary Hugging Face model cache is now typically `~/.cache/termipals/models/`.*

## 🛠️ Development

1.  **Clone the repository** (if you haven't already):
    ```bash
    # git clone ...
    # cd termipals
    ```
2.  **Ensure your virtual environment is activated**:
    If you followed the installation steps using `uv`, activate it via:
    ```bash
    source .venv/bin/activate  # On Windows, use: .venv\Scripts\activate
    ```
3.  **Install development dependencies** (if you have a `[dev]` extra in `setup.py`):
    ```bash
    uv pip install -e ".[dev]"
    ```
    *(Ensure your `setup.py` includes a `[dev]` extra with tools like `pytest`, `flake8` etc.)*

## 📝 License

MIT License - feel free to use and modify!

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
If you encounter any issues or have feature suggestions, please open an issue on GitHub.