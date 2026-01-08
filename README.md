# Vision Desktop Automation

A vision-based desktop automation tool that uses AI vision models to locate and interact with desktop icons and applications.

## Features

- **Vision-based icon detection**: Uses advanced vision models to locate icons and applications on your desktop
- **Cross-platform support**: Works on Windows, macOS, and Linux
- **Desktop automation**: Automatically clicks icons, types text, and saves files
- **Blog post automation**: Fetches blog posts and saves them to text files using desktop applications

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. For Windows, also install:
```bash
pip install pywin32
```

## Usage

### Test Vision Grounding

Test the vision model to ensure it can detect icons on your desktop:

```bash
python -m vision_automation.main --test
```


### Run Automation

Run the full automation workflow:

```bash
python -m vision_automation.main
```

Or specify a target object/icon:
```bash
python -m vision_automation.main --object "TextEdit"
```

## Requirements

- Python = 3.12
- PyTorch >= 2.0.0
- See `requirements.txt` for full list of dependencies

## Project Structure

- `vision_automation/` - Main package
  - `main.py` - Entry point and CLI
  - `vision_grounding.py` - Vision model for icon detection
  - `automation.py` - Desktop automation logic
  - `utils.py` - Utility functions
  - `config.py` - Configuration settings

