<img src="assets/banner.webp" width="100%" alt="transcriptor-placas-asistido banner"/>

<p align="center"><a href="README.md">Español</a> · <b>English</b></p>

# 🏭 Assisted Industrial Nameplate Transcriber V1

> Professional AI-assisted transcription system for the technical nameplates of industrial motors

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.29+-red.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Production%20Ready-success.svg)]()

---

## 📋 Table of Contents

- [Description](#-description)
- [Key Features](#-key-features)
- [Demo](#-demo)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Project Structure](#-project-structure)
- [Technologies](#-technologies)
- [Use Cases](#-use-cases)
- [Roadmap](#-roadmap)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🎯 Description

**Assisted Nameplate Transcriber** is a professional web application that combines **local OCR** (EasyOCR) and **AI APIs** (GPT-4o-mini) to extract data from the technical nameplates of industrial motors efficiently and accurately.

### **Problem It Solves**

Industrial companies maintain inventories of thousands of motors, each with technical nameplates holding critical information (brand, model, power, voltage, etc.). Transcribing this information by hand is:

- ⏰ **Slow**: 3-5 minutes per motor
- ❌ **Error-prone**: Manual typing introduces errors
- 📊 **Not scalable**: Projects with >1000 motors take weeks

### **Our Solution**

An **AI-assisted transcription** system that:

- 🤖 **Automatically extracts** data from images with OCR or an API
- ✏️ **Allows human validation** row by row to guarantee accuracy
- 💾 **Auto-saves** progress with automatic checkpoints
- 📊 **Exports** consolidated results to Excel

---

## ✨ Key Features

### 🎯 **Assisted Transcription Mode V2**

- **On-Demand Processing**: Processes one image at a time as you go
- **Dual-Method**: Choose Local OCR (free) or the OpenAI API (GPT-4o-mini) per image
- **Smart Consolidation**: Merges data from multiple images per asset
  - PLACA 1, PLACA 2, PLACA 3 → A single row
  - SCADA 1, SCADA 2 → Concatenated codes
- **Automatic Checkpoints**: Saves progress after each processed image
- **Manual Validation**: Review and correct each field before saving
- **Consolidated Excel Export**: One BarCode = One row with all the merged data

### 📊 **Results Tab**

- View of all processed assets
- Statistics by method (OCR vs API)
- Multiple export formats:
  - **Consolidated Excel** (one row per BarCode) ⭐
  - CSV (expanded table)
  - JSON (raw format)

### 🔍 **Advanced Features**

- **Dual View**: Original + Preprocessed side by side
- **Interactive OCR Canvas**: Mark areas of interest on the image
- **Color Coding**: Green (high confidence) / Yellow (review) / Red (error)
- **Keyboard Shortcuts**: Tab, Enter, arrows for quick navigation
- **Cross-Validation**: Checks brand/model consistency, P=V×I, etc.

---

## 🎬 Demo

### Main View
```
┌─────────────────────────────────────────────────────────────┐
│  📝 Assisted Transcription V2                               │
├─────────────────────────────────────────────────────────────┤
│  BarCode: 18057  [< Previous] [Next >]                     │
│                                                              │
│  ┌──────────────┐  ┌──────────────┐                        │
│  │   Original   │  │ Preprocessed │                        │
│  │    [IMG]     │  │    [IMG]     │                        │
│  └──────────────┘  └──────────────┘                        │
│                                                              │
│  Type: [PLACA 1 ▼]  Method: [OpenAI API ▼]                │
│  [🤖 Extract with API]                                      │
│                                                              │
│  ┌── Form ───────────────────────────────────────────────┐ │
│  │ Brand:         [ABB                    ] ✅            │ │
│  │ Model:         [M2BAX 100LA4           ] ✅            │ │
│  │ Power:         [3 kW                   ] ✅            │ │
│  │ Voltage:       [380V                   ] ✅            │ │
│  │ RPM:           [1500                   ] ✅            │ │
│  │ ...                                                     │ │
│  └────────────────────────────────────────────────────────┘ │
│                                                              │
│  [💾 Save and Continue]  [🔄 Next Image]                   │
└─────────────────────────────────────────────────────────────┘
```

### Workflow
```mermaid
graph LR
    A[Load Excel] --> B[Select BarCode]
    B --> C{Choose Method}
    C -->|Local OCR| D[OCR Extraction]
    C -->|OpenAI API| E[GPT-4o Extraction]
    D --> F[Review Fields]
    E --> F
    F --> G[Save]
    G --> H[Auto-checkpoint]
    H --> I{More images?}
    I -->|Yes| B
    I -->|No| J[Export Excel]
```

---

## 🚀 Installation

### **System Requirements**

- **Python**: 3.10 or higher
- **RAM**: 8GB minimum (16GB recommended)
- **Disk**: 5GB free (OCR models)
- **GPU**: Optional (speeds up OCR 3x, but works on CPU)

### **Quick Installation**

```bash
# 1. Clone the repository
git clone https://github.com/arielgiamportone/transcriptor-placas-asistido.git
cd transcriptor-placas-asistido

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# or
.venv\Scripts\activate  # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure the API Key (optional, for API mode)
cp .env.example .env
# Edit .env and add: OPENAI_API_KEY=sk-tu-api-key

# 5. Run the application
streamlit run app.py
```

### **Installation with Docker** (Optional)

```bash
docker build -t transcriptor-placas .
docker run -p 8501:8501 transcriptor-placas
```

---

## 💡 Quick Start

### **Option 1: Local OCR (Free, no API Key)**

```bash
streamlit run app.py
```

1. Go to **"📝 Transcripción Asistida"**
2. Load an Excel file with a `BarCode` column and columns with image paths
3. For each image:
   - Select **"OCR Local"**
   - Click **"🔍 Extraer con OCR"**
   - Review and correct the fields
   - **"💾 Guardar y Continuar"**
4. In the **"📊 Resultados"** tab:
   - Click **"📊 Exportar Excel Consolidado"**

**Estimated time**: 45-60 seconds per motor (OCR + validation)

### **Option 2: OpenAI API (Paid, more accurate)**

```bash
# Configure the API Key
export OPENAI_API_KEY="sk-tu-api-key"  # Linux/Mac
# or
$env:OPENAI_API_KEY="sk-tu-api-key"  # Windows

streamlit run app.py
```

1. Same steps as Local OCR, but select **"API OpenAI"**
2. Choose a model: **GPT-4o-mini** (recommended: fast and inexpensive)

**Estimated time**: 30-40 seconds per motor (API + validation)  
**Estimated cost**: ~$0.002 per motor with GPT-4o-mini

### **Option 3: Resume from a Checkpoint**

```bash
streamlit run app.py
```

1. In the sidebar: **"📂 Continuar desde Checkpoint"**
2. Select the most recent checkpoint
3. It automatically resumes from where you left off

---

## 📁 Project Structure

```
transcriptor-placas-asistido/
├── app.py                          # 🚀 Main entry point (Streamlit Multi-Page)
├── assisted_transcription_ui_v2.py # 📝 Main logic of Assisted Transcription V2
├── requirements.txt                # 📦 Python dependencies
├── config.yaml                     # ⚙️ Model and parameter configuration
├── .env.example                    # 🔑 Template for API keys
├── .gitignore                      # 🚫 Files ignored by Git
│
├── pages/                          # 📄 Additional Streamlit pages
│   └── 1_📝_Transcripcion_Asistida.py  # Assisted transcription wrapper
│
├── modules/                        # 🧩 Core system modules
│   ├── api_extractor.py            # OpenAI/Anthropic/Google API
│   ├── ocr_assistant.py            # EasyOCR + preprocessing
│   ├── excel_image_extractor.py    # Reading Excel + images
│   ├── image_preprocessor.py       # Image preprocessing
│   ├── intelligent_validator.py    # Data cross-validation
│   ├── config.py                   # Configuration loader
│   └── shared_results.py           # State shared between tabs
│
├── Data/                           # 📂 Input data
│   └── <BarCode>/                  # Folders per BarCode with images
│
├── outputs/                        # 📊 Results and checkpoints
│   ├── checkpoints/                # Automatic checkpoints (.json)
│   ├── transcription_consolidated.xlsx  # 📊 Consolidated Excel (final output)
│   └── transcription_results.csv   # Expanded CSV
│
├── logs/                           # 📝 Execution logs
│
├── docs/                           # 📚 Additional documentation
│   ├── GUIA_USUARIO.md             # Step-by-step guide
│   ├── API_REFERENCE.md            # Function reference
│   └── TROUBLESHOOTING.md          # Troubleshooting
│
└── tests/                          # 🧪 Unit tests
    ├── test_api_extractor.py
    ├── test_ocr_assistant.py
    └── test_validator.py
```

---

## 🛠 Technologies

### **Backend & Processing**

| Technology | Version | Use |
|-----------|---------|-----|
| **Python** | 3.10+ | Main language |
| **Pandas** | 2.0+ | Data manipulation |
| **OpenCV** | 4.8+ | Image preprocessing |
| **EasyOCR** | 1.7+ | Local OCR with pre-trained models |
| **PyTorch** | 2.1+ | Backend for EasyOCR |

### **AI APIs**

| API | Model | Cost (per 1M tokens) | Speed |
|-----|--------|----------------------|-----------|
| **OpenAI GPT-4o-mini** | gpt-4o-mini-2024-07-18 | Input: $0.150 / Output: $0.600 | ⚡ Fast |
| **OpenAI GPT-4o** | gpt-4o-2024-08-06 | Input: $2.50 / Output: $10.00 | 🚀 Very fast |
| **OpenAI GPT-4 Turbo** | gpt-4-turbo-2024-04-09 | Input: $10.00 / Output: $30.00 | ⚡ Fast |

**Recommended**: GPT-4o-mini (best cost/accuracy balance)

### **Frontend & UI**

- **Streamlit**: Interactive web framework
- **Streamlit Canvas**: Interactive canvas to mark OCR areas
- **Pillow**: Image display

### **Utilities**

- **Loguru**: Structured logging
- **python-dotenv**: Environment variable management
- **PyYAML**: Configuration
- **openpyxl**: Excel reading/writing

---

## 🎯 Use Cases

### **Case 1: Industrial Audit (500 motors)**

**Scenario**: A company must audit the motors in its plant

**Solution**:
1. Technicians photograph the nameplates with a smartphone
2. They load an Excel file with the image paths
3. An operator transcribes with Local OCR (free)
4. Exports the consolidated Excel for analysis

**Results**:
- ⏱️ Time: 7 hours (vs 25 hours manual)
- 💰 Cost: $0 (local OCR)
- ✅ Accuracy: 94% with human validation

### **Case 2: Digitizing a Historical Archive (5000 motors)**

**Scenario**: Digitize a physical archive of record cards for old motors

**Solution**:
1. Scan the record cards with technical nameplates
2. Use the GPT-4o-mini API for fast extraction
3. Human validation only for critical fields
4. Export to the corporate database

**Results**:
- ⏱️ Time: 35 hours (vs 200 hours manual)
- 💰 Cost: $10 (5000 × $0.002)
- ✅ Accuracy: 97% with selective validation

### **Case 3: Predictive Maintenance (Continuous updating)**

**Scenario**: Update the database every time a motor is replaced

**Solution**:
1. A technician captures the nameplate of the new motor
2. Uses the app to transcribe on-site
3. Automatic checkpoints save to the cloud
4. Data synchronized with the ERP in real time

**Results**:
- ⏱️ Time: <1 minute per motor
- 💰 Cost: Negligible
- ✅ Updating: Real time

---

## 🗺 Roadmap

### **✅ V1.0 - Current (Completed)**

- [x] Assisted transcription with Local OCR
- [x] OpenAI API integration (GPT-4o-mini, GPT-4o, GPT-4 Turbo)
- [x] Automatic checkpoints
- [x] Multi-image consolidation
- [x] Consolidated Excel export
- [x] Data cross-validation
- [x] Interactive OCR canvas

### **🚧 V1.1 - Next Release (Q1 2025)**

- [ ] Export to multiple formats (JSON, CSV, XML)
- [ ] Import from Fast Processing (Batch)
- [ ] Advanced statistics dashboard
- [ ] Customizable keyboard shortcuts
- [ ] Dark mode

### **🔮 V2.0 - Future (Q2 2025)**

- [ ] Fine-tuning of models with our own data
- [ ] Automatic detection of the optimal method per image
- [ ] User and permission system (multi-user)
- [ ] REST API for integration with ERP/CMMS
- [ ] Mobile app for field capture

### **💡 Ideas Under Consideration**

- [ ] Google Lens / Tesseract OCR as alternatives
- [ ] Support for nameplates in other languages (German, Chinese)
- [ ] Direct export to SAP/Maximo/other CMMS
- [ ] Blockchain for an immutable audit trail of changes

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the project
2. Create a branch (`git checkout -b feature/nueva-funcionalidad`)
3. Commit your changes (`git commit -m 'Agregar nueva funcionalidad'`)
4. Push to the branch (`git push origin feature/nueva-funcionalidad`)
5. Open a Pull Request

### **Contribution Guidelines**

- Follow PEP 8 for Python code style
- Add tests for new features
- Update the documentation if needed
- Use descriptive commits (conventional: feat, fix, docs, etc.)

---

## 📄 License

This project is licensed under the MIT license. See the [LICENSE](LICENSE) file for more details.

---

## 📧 Contact

- **Author**: Ariel Giamportone
- **LinkedIn**: [agiamportone](https://www.linkedin.com/in/agiamportone/)
- **GitHub**: [@https://github.com/arielgiamportone/](https://github.com/arielgiamportone/)

---

## 🙏 Acknowledgements

- **EasyOCR** for the excellent OCR framework
- **OpenAI** for the GPT-4 APIs
- **Streamlit** for making web development so simple
- The open-source community for the libraries used

---

## ⭐ If this project helped you, give it a star on GitHub!

```bash
git clone https://github.com/arielgiamportone/transcriptor-placas-asistido.git
cd transcriptor-placas-asistido
pip install -r requirements.txt
streamlit run app.py
```

**Start transcribing in minutes!** 🚀
