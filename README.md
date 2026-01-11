# AR Face Filters

Real-time augmented reality face filters using OpenCV and deep learning. This project applies fun filters (sunglasses, mustache, and hat) to detected faces in real-time using your webcam.

## Features

- **Real-time face detection** using Caffe DNN model
- **AR overlays**: Sunglasses, mustache, and hat
- **Automatic positioning** based on facial landmarks

## Requirements

- Python 3.7+
- Webcam

## Installation

1. Clone this repository:
```bash
git clone https://github.com/Krishna11848/AR.git
cd AR
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Using Jupyter Notebook
Open and run `main.ipynb` in Jupyter Notebook or JupyterLab.

### Using Python Script
```bash
python main.py
```

Press `q` to quit the application.

## Project Structure

```
AR/
├── main.ipynb                                    # Jupyter notebook
├── deploy.prototxt                               # Face detection model config
├── res10_300x300_ssd_iter_140000.caffemodel     # Pre-trained face detection model
├── WhatsApp Image 2025-08-10 at 14.11.26_f01447d3.jpg  # Sunglasses overlay
├── WhatsApp Image 2025-08-10 at 14.11.26_aadb1e72.jpg  # Mustache overlay
├── WhatsApp Image 2025-08-10 at 14.11.26_a2111f08.jpg  # Hat overlay
└── requirements.txt                              # Python dependencies
```

## How It Works

1. **Face Detection**: Uses OpenCV's DNN module with a pre-trained Caffe model (SSD - Single Shot Detector)
2. **Overlay Positioning**: Calculates facial proportions to position filters accurately
3. **Alpha Blending**: Blends overlay images with the video frame using alpha channels

## Troubleshooting

- **Camera not found**: Ensure your webcam is connected and not being used by another application
- **Import errors**: Make sure all dependencies are installed: `pip install -r requirements.txt`
- **Model files missing**: Ensure `deploy.prototxt` and `res10_300x300_ssd_iter_140000.caffemodel` are in the project directory

## License

This project is open source and available for educational purposes.
