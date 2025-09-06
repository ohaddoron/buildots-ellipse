# Interactive Ellipse Detection Model Evaluator

A comprehensive Dash web application for evaluating and comparing ellipse detection models with an intuitive interface.

## Features

### 🎯 **Interactive Model Selection**
- Add multiple models with custom descriptions
- Remove models from the evaluation list
- Clear all models at once

### 📊 **Comprehensive Evaluation Metrics**
- **Classification Performance**: Accuracy, Precision, Recall, F1, PR-AUC
- **Ellipse Regression**: Center error, Axis errors, Angle error
- **Shape Overlap**: IoU, Dice coefficient, Chamfer distance
- **Categorized Analysis**: Elongated vs near-circular ellipses

### 📈 **Visual Comparisons**
- Interactive charts comparing model performance
- Side-by-side metric comparisons
- Exportable data tables

### 💾 **Data Export**
- Download results as CSV files
- Export individual metric tables
- Save evaluation configurations

## Installation

1. **Install Dependencies**:
   ```bash
   pip install -r dash_requirements.txt
   ```

2. **Launch the App**:
   ```bash
   python3 launch_dash_app.py
   ```
   
   Or directly:
   ```bash
   python3 dash_evaluation_app.py
   ```

3. **Access the Interface**:
   Open your browser to `http://localhost:8050`

## Usage Guide

### 1. **Configure Dataset**
- **Validation Manifest**: Path to your validation data file
- **Image Root**: Optional root directory for images
- **Batch Size**: Number of samples per batch (default: 32)
- **Image Size**: Input image size (default: 64)
- **Workers**: Number of data loading workers (default: 4)

Click **"Load Dataset"** to initialize the evaluation environment.

### 2. **Add Models**
- **Model Path**: Path to your model checkpoint (`.ckpt` file)
- **Model Description**: Custom name/description for the model

Click **"Add Model"** to add to the evaluation list.

### 3. **Run Evaluation**
Click **"Evaluate All"** to run comprehensive evaluation on all selected models.

### 4. **View Results**
- **Summary**: Overview of evaluation results
- **Classification Table**: Binary classification performance
- **Regression Table**: Ellipse parameter prediction accuracy
- **Charts**: Visual performance comparisons

### 5. **Export Data**
- Click the download button on any table to export as CSV
- Results are automatically formatted for easy analysis

## Example Workflow

```bash
# 1. Start the app
python3 launch_dash_app.py

# 2. In the web interface:
#    - Set Validation Manifest: "val_split.txt"
#    - Set Image Root: "images/"
#    - Click "Load Dataset"

# 3. Add models:
#    - Model Path: "runs/exp1/best.ckpt"
#    - Description: "Baseline Model"
#    - Click "Add Model"
#
#    - Model Path: "runs/exp2/best.ckpt" 
#    - Description: "Improved Model"
#    - Click "Add Model"

# 4. Evaluate:
#    - Click "Evaluate All"

# 5. Analyze results and export data as needed
```

## Advanced Configuration

### Command Line Options
```bash
python3 dash_evaluation_app.py --help
```

Options:
- `--host`: Host address (default: 127.0.0.1)
- `--port`: Port number (default: 8050)
- `--debug`: Enable debug mode

### Custom Styling
The app uses Bootstrap components and can be customized by modifying the `external_stylesheets` parameter in the Dash app initialization.

## Troubleshooting

### Common Issues

1. **"No module named 'dash'"**
   ```bash
   pip install -r dash_requirements.txt
   ```

2. **"Model loading failed"**
   - Check model path is correct
   - Ensure model is compatible with EllipseNet architecture
   - Verify checkpoint format

3. **"Dataset loading failed"**
   - Verify manifest file path
   - Check image root directory
   - Ensure manifest format is correct

4. **"CUDA out of memory"**
   - Reduce batch size
   - Use CPU evaluation: modify device in evaluator

### Performance Tips

- **Batch Size**: Larger batches = faster evaluation, but more memory
- **Workers**: More workers = faster data loading, but more CPU usage
- **Image Size**: Smaller images = faster processing, but potentially lower accuracy

## File Structure

```
├── dash_evaluation_app.py      # Main Dash application
├── launch_dash_app.py          # Simple launcher script
├── dash_requirements.txt       # Python dependencies
├── DASH_APP_README.md         # This documentation
└── selected_models.json       # Auto-generated model list
```

## Integration with Existing Code

The Dash app uses the same evaluation logic as the command-line tools:
- `EllipseEvaluator` class for model evaluation
- `EllipseDataset` for data loading
- Same metrics and calculations
- Compatible with existing model checkpoints

## Support

For issues or questions:
1. Check the troubleshooting section above
2. Verify your model and data formats
3. Ensure all dependencies are installed correctly