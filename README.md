# ML-Powered Procurement Negotiation Recommender

A comprehensive machine learning application built with Python and Tkinter that provides intelligent negotiation recommendations for procurement professionals.

# Features

# Machine Learning Models
- **Random Forest Regressor**: Predicts negotiation success probability
- **Gradient Boosting Regressor**: Estimates potential cost savings
- **Rule-based Strategy Engine**: Recommends optimal negotiation approaches

# Comprehensive Analysis
- Success probability assessment with interpretation
- Potential savings calculation and risk-adjusted targets
- Strategic recommendations based on supplier characteristics
- Risk factor identification and mitigation suggestions
- Detailed preparation checklists

# User-Friendly Interface
- Intuitive Tkinter GUI with organized input sections
- Real-time input validation and error handling
- Sample data loading for quick testing
- Detailed results display with professional formatting
- Clear and actionable recommendations

## Installation

### Prerequisites
- Python 3.7 or higher
- tkinter (usually included with Python)

### Setup
1. Clone or download the project files
2. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

### Running the Application
```bash
python negotiation_recommender_app.py
```

### Using the Application
1. **Fill in Supplier Information**: Select supplier details from dropdowns
2. **Enter Contract Details**: Input contract value, quantity, and timeline
3. **Add Performance Metrics**: Rate supplier performance across various dimensions
4. **Get Recommendations**: Click "Get Negotiation Recommendations" button
5. **Review Results**: Analyze the detailed report with actionable insights

### Quick Testing
- Use the "Load Sample Data" button to populate fields with random data
- Test different scenarios by modifying individual fields
- Use "Clear All Fields" to start fresh

## Dataset Structure

### Input Features (23 columns)
- **Supplier Information**: Name, Category, Region, Contract Type, Tier
- **Market Conditions**: Current market state, risk level
- **Contract Details**: Value, quantity, lead time
- **Performance Metrics**: Rating, delivery performance, price competitiveness
- **Relationship Factors**: Relationship score, strategic importance
- **Capabilities**: Financial stability, innovation capability

### ML Targets
- **Negotiation Success Probability**: Likelihood of favorable outcome (0-1)
- **Potential Savings Percentage**: Expected cost reduction (0-0.25)
- **Recommended Strategy**: Optimal negotiation approach

## Model Performance

The application uses two trained ML models:

### Success Prediction Model (Random Forest)
- Features: All supplier and contract characteristics
- Target: Negotiation success probability
- Considers supplier tier, market conditions, relationship quality

### Savings Prediction Model (Gradient Boosting)
- Features: Same input features as success model
- Target: Potential cost savings percentage
- Factors in volume discounts, market dynamics, price competitiveness

## Application Architecture

```
negotiation_recommender_app.py
├── NegotiationRecommenderApp (Main Class)
├── Data Loading & Preprocessing
├── ML Model Training
├── GUI Creation & Management
├── Input Validation
├── Prediction & Analysis
└── Results Display
```

## Key Components

### Data Management
- Automatic dataset creation if not present
- Label encoding for categorical variables
- Feature engineering and validation

### Machine Learning Pipeline
- Train/test split with proper validation
- Model selection and hyperparameter tuning
- Feature importance analysis

### User Interface
- Organized input sections with validation
- Professional results formatting
- Error handling and user feedback

## Customization

### Adding New Features
1. Update the dataset creation function
2. Add new input fields to the GUI
3. Modify the feature_columns list
4. Retrain models with new features

### Modifying Strategies
- Edit the `get_negotiation_strategy_for_input()` method
- Add new rule-based logic for strategy selection
- Customize strategy descriptions in results display

### Enhancing Predictions
- Experiment with different ML algorithms
- Add ensemble methods or deep learning models
- Implement cross-validation and model selection

## File Structure

```
project/
├── negotiation_recommender_app.py    # Main application
├── procurement_negotiation_dataset.csv # Generated dataset
├── requirements.txt                   # Python dependencies
└── README.md                         # This file
```

## Technical Details

### Libraries Used
- **pandas**: Data manipulation and analysis
- **scikit-learn**: Machine learning models and preprocessing
- **numpy**: Numerical computations
- **tkinter**: GUI framework
- **joblib**: Model serialization (if needed)

### Performance Considerations
- Models train quickly on 1000-record dataset
- Real-time predictions with minimal latency
- Efficient memory usage with proper data handling


### Potential Improvements
- Add historical negotiation outcome tracking
- Implement A/B testing for strategy effectiveness
- Include external market data integration
- Add export functionality for reports
- Implement user authentication and data persistence

## Troubleshooting

### Common Issues
1. **Import Errors**: Ensure all required packages are installed
2. **Display Issues**: Check tkinter installation and display settings
3. **Data Issues**: Verify dataset creation and file permissions
4. **Model Issues**: Check feature alignment and data types



## License

This project is provided as-is for educational and professional use. Feel free to modify and extend according to your needs.

## Contributing

Contributions are welcome! Please:
1. Test your changes thoroughly
2. Follow existing code style and conventions
3. Document new features or modifications
4. Ensure compatibility with existing functionality
