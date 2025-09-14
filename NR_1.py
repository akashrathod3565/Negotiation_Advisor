
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tkinter as tk
from tkinter import ttk, messagebox
import joblib
import os

class NegotiationRecommenderApp:
    def __init__(self, root):
        self.root = root
        self.root.title("ML-Powered Procurement Negotiation Recommender")
        self.root.geometry("1200x800")

        # Load and prepare data
        self.load_and_prepare_data()

        # Train ML models
        self.train_models()

        # Create GUI
        self.create_gui()

    def load_and_prepare_data(self):
        """Load the dataset and prepare it for ML training"""
        # Check if dataset exists, if not create it
        if not os.path.exists('procurement_negotiation_dataset.csv'):
            self.create_dataset()

        self.df = pd.read_csv('procurement_negotiation_dataset.csv')

        # Store unique values for dropdowns
        self.suppliers = sorted(self.df['supplier_name'].unique())
        self.categories = sorted(self.df['category'].unique())
        self.regions = sorted(self.df['region'].unique())
        self.contract_types = sorted(self.df['contract_type'].unique())
        self.supplier_tiers = sorted(self.df['supplier_tier'].unique())
        self.market_conditions = sorted(self.df['market_condition'].unique())
        self.risk_levels = sorted(self.df['risk_level'].unique())

        # Prepare features for ML
        categorical_columns = ['supplier_name', 'category', 'region', 'contract_type', 
                             'supplier_tier', 'market_condition', 'risk_level']

        self.label_encoders = {}
        self.df_encoded = self.df.copy()

        # Encode categorical variables
        for col in categorical_columns:
            le = LabelEncoder()
            self.df_encoded[col] = le.fit_transform(self.df[col])
            self.label_encoders[col] = le

        # Define features for ML model
        self.feature_columns = ['supplier_name', 'category', 'region', 'contract_type', 
                               'supplier_tier', 'market_condition', 'risk_level', 
                               'contract_value', 'quantity', 'lead_time_days', 
                               'supplier_rating', 'historical_delivery_performance',
                               'price_competitiveness_score', 'relationship_score',
                               'market_price_index', 'negotiation_complexity',
                               'volume_discount_eligible', 'strategic_importance',
                               'supplier_financial_stability', 'innovation_capability']

    def create_dataset(self):
        """Create the dataset if it doesn't exist"""
        print("Creating dataset...")
        np.random.seed(42)

        # Define categories and values for realistic procurement data
        suppliers = ['TechCorp Ltd', 'InnoSupply Inc', 'GlobalTech Solutions', 'ReliableParts Co', 'QualityVendor LLC',
                    'PremiumSupply Group', 'EfficientSystems', 'TrustedPartner Ltd', 'CostEffectiveSupply', 'FlexibleVendor Inc']

        categories = ['IT Equipment', 'Office Supplies', 'Manufacturing Parts', 'Professional Services', 
                     'Software Licenses', 'Raw Materials', 'Consulting', 'Maintenance Services']

        regions = ['North America', 'Europe', 'Asia-Pacific', 'Latin America', 'Middle East & Africa']

        contract_types = ['Fixed Price', 'Cost Plus', 'Time & Materials', 'Performance Based']

        risk_levels = ['Low', 'Medium', 'High']

        market_conditions = ['Stable', 'Volatile', 'Growing', 'Declining']

        supplier_tiers = ['Preferred', 'Standard', 'New', 'Strategic']

        # Generate 1000 records
        n_records = 1000

        data = {
            'supplier_name': np.random.choice(suppliers, n_records),
            'category': np.random.choice(categories, n_records),
            'region': np.random.choice(regions, n_records),
            'contract_type': np.random.choice(contract_types, n_records),
            'supplier_tier': np.random.choice(supplier_tiers, n_records),
            'market_condition': np.random.choice(market_conditions, n_records),
            'risk_level': np.random.choice(risk_levels, n_records),
            'contract_value': np.random.lognormal(10, 1.5, n_records).astype(int),
            'quantity': np.random.randint(1, 1000, n_records),
            'lead_time_days': np.random.randint(1, 120, n_records),
            'supplier_rating': np.random.uniform(1, 5, n_records).round(2),
            'historical_delivery_performance': np.random.uniform(0.6, 1.0, n_records).round(2),
            'price_competitiveness_score': np.random.uniform(1, 10, n_records).round(2),
            'relationship_score': np.random.uniform(1, 10, n_records).round(2),
            'market_price_index': np.random.uniform(0.8, 1.2, n_records).round(2),
            'negotiation_complexity': np.random.uniform(1, 10, n_records).round(2),
            'volume_discount_eligible': np.random.choice([0, 1], n_records, p=[0.3, 0.7]),
            'strategic_importance': np.random.uniform(1, 10, n_records).round(2),
            'supplier_financial_stability': np.random.uniform(1, 10, n_records).round(2),
            'innovation_capability': np.random.uniform(1, 10, n_records).round(2),
        }

        # Calculate negotiation success probability based on multiple factors
        def calculate_negotiation_success(row):
            base_success = 0.5

            # Supplier tier impact
            tier_bonus = {'Strategic': 0.2, 'Preferred': 0.15, 'Standard': 0.05, 'New': -0.1}
            base_success += tier_bonus.get(row['supplier_tier'], 0)

            # Market condition impact
            market_bonus = {'Stable': 0.1, 'Growing': 0.05, 'Volatile': -0.05, 'Declining': 0.1}
            base_success += market_bonus.get(row['market_condition'], 0)

            # Risk level impact
            risk_penalty = {'Low': 0.1, 'Medium': 0, 'High': -0.15}
            base_success += risk_penalty.get(row['risk_level'], 0)

            # Rating and relationship impact
            base_success += (row['supplier_rating'] - 3) * 0.05
            base_success += (row['relationship_score'] - 5) * 0.02
            base_success += (row['price_competitiveness_score'] - 5) * 0.02

            # Add some randomness
            base_success += np.random.normal(0, 0.1)

            return max(0.1, min(0.95, base_success))

        # Calculate potential savings percentage
        def calculate_potential_savings(row):
            base_savings = 0.05  # 5% base savings

            # Volume discount impact
            if row['volume_discount_eligible']:
                base_savings += min(0.15, row['contract_value'] / 1000000 * 0.1)

            # Market conditions impact
            market_savings = {'Stable': 0.02, 'Growing': -0.01, 'Volatile': 0.0, 'Declining': 0.05}
            base_savings += market_savings.get(row['market_condition'], 0)

            # Supplier relationship impact
            base_savings += (row['relationship_score'] - 5) * 0.01

            # Price competitiveness impact (higher score = more room for negotiation)
            base_savings += (10 - row['price_competitiveness_score']) * 0.01

            # Add randomness
            base_savings += np.random.normal(0, 0.02)

            return max(0.01, min(0.25, base_savings))

        # Generate target variables
        df = pd.DataFrame(data)
        df['negotiation_success_probability'] = df.apply(calculate_negotiation_success, axis=1)
        df['potential_savings_percentage'] = df.apply(calculate_potential_savings, axis=1)

        # Calculate recommended negotiation strategy
        def get_negotiation_strategy(row):
            strategies = []

            if row['supplier_tier'] == 'Strategic':
                strategies.append('Partnership Focus')
            elif row['contract_value'] > 500000:
                strategies.append('Value-Based Negotiation')

            if row['volume_discount_eligible']:
                strategies.append('Volume Leverage')

            if row['risk_level'] == 'High':
                strategies.append('Risk Mitigation Focus')
            elif row['market_condition'] == 'Volatile':
                strategies.append('Flexible Terms')

            if row['price_competitiveness_score'] < 5:
                strategies.append('Market Benchmarking')

            if row['relationship_score'] > 7:
                strategies.append('Collaborative Approach')
            elif row['relationship_score'] < 4:
                strategies.append('Competitive Bidding')

            if not strategies:
                strategies.append('Standard Negotiation')

            return ', '.join(strategies[:3])  # Limit to top 3 strategies

        df['recommended_strategy'] = df.apply(get_negotiation_strategy, axis=1)

        # Save the dataset
        df.to_csv('procurement_negotiation_dataset.csv', index=False)
        print("Dataset created successfully!")

    def train_models(self):
        """Train ML models for prediction"""
        X = self.df_encoded[self.feature_columns]

        # Train model for negotiation success probability
        y_success = self.df_encoded['negotiation_success_probability']
        X_train, X_test, y_train, y_test = train_test_split(X, y_success, test_size=0.2, random_state=42)

        self.success_model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.success_model.fit(X_train, y_train)

        # Train model for potential savings
        y_savings = self.df_encoded['potential_savings_percentage']
        X_train, X_test, y_train, y_test = train_test_split(X, y_savings, test_size=0.2, random_state=42)

        self.savings_model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        self.savings_model.fit(X_train, y_train)

        print("Models trained successfully!")

    def create_gui(self):
        """Create the main GUI interface"""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)

        # Title
        title_label = ttk.Label(main_frame, text="ML-Powered Negotiation Recommender", 
                               font=('Arial', 16, 'bold'))
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))

        # Input fields
        self.create_input_fields(main_frame)

        # Buttons
        self.create_buttons(main_frame)

        # Results frame
        self.create_results_frame(main_frame)

    def create_input_fields(self, parent):
        """Create input fields for supplier information"""
        # Supplier Information Section
        supplier_frame = ttk.LabelFrame(parent, text="Supplier Information", padding="10")
        supplier_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        supplier_frame.columnconfigure(1, weight=1)
        supplier_frame.columnconfigure(3, weight=1)

        # Row 1
        ttk.Label(supplier_frame, text="Supplier:").grid(row=0, column=0, sticky=tk.W, padx=(0, 5))
        self.supplier_var = tk.StringVar()
        supplier_combo = ttk.Combobox(supplier_frame, textvariable=self.supplier_var, 
                                     values=self.suppliers, state="readonly")
        supplier_combo.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=(0, 20))

        ttk.Label(supplier_frame, text="Category:").grid(row=0, column=2, sticky=tk.W, padx=(0, 5))
        self.category_var = tk.StringVar()
        category_combo = ttk.Combobox(supplier_frame, textvariable=self.category_var,
                                     values=self.categories, state="readonly")
        category_combo.grid(row=0, column=3, sticky=(tk.W, tk.E))

        # Row 2
        ttk.Label(supplier_frame, text="Region:").grid(row=1, column=0, sticky=tk.W, padx=(0, 5), pady=(10, 0))
        self.region_var = tk.StringVar()
        region_combo = ttk.Combobox(supplier_frame, textvariable=self.region_var,
                                   values=self.regions, state="readonly")
        region_combo.grid(row=1, column=1, sticky=(tk.W, tk.E), padx=(0, 20), pady=(10, 0))

        ttk.Label(supplier_frame, text="Contract Type:").grid(row=1, column=2, sticky=tk.W, padx=(0, 5), pady=(10, 0))
        self.contract_type_var = tk.StringVar()
        contract_combo = ttk.Combobox(supplier_frame, textvariable=self.contract_type_var,
                                     values=self.contract_types, state="readonly")
        contract_combo.grid(row=1, column=3, sticky=(tk.W, tk.E), pady=(10, 0))

        # Row 3
        ttk.Label(supplier_frame, text="Supplier Tier:").grid(row=2, column=0, sticky=tk.W, padx=(0, 5), pady=(10, 0))
        self.supplier_tier_var = tk.StringVar()
        tier_combo = ttk.Combobox(supplier_frame, textvariable=self.supplier_tier_var,
                                 values=self.supplier_tiers, state="readonly")
        tier_combo.grid(row=2, column=1, sticky=(tk.W, tk.E), padx=(0, 20), pady=(10, 0))

        ttk.Label(supplier_frame, text="Market Condition:").grid(row=2, column=2, sticky=tk.W, padx=(0, 5), pady=(10, 0))
        self.market_condition_var = tk.StringVar()
        market_combo = ttk.Combobox(supplier_frame, textvariable=self.market_condition_var,
                                   values=self.market_conditions, state="readonly")
        market_combo.grid(row=2, column=3, sticky=(tk.W, tk.E), pady=(10, 0))

        # Contract Details Section
        contract_frame = ttk.LabelFrame(parent, text="Contract Details", padding="10")
        contract_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        contract_frame.columnconfigure(1, weight=1)
        contract_frame.columnconfigure(3, weight=1)

        # Contract Value and Quantity
        ttk.Label(contract_frame, text="Contract Value ($):").grid(row=0, column=0, sticky=tk.W, padx=(0, 5))
        self.contract_value_var = tk.StringVar()
        contract_value_entry = ttk.Entry(contract_frame, textvariable=self.contract_value_var)
        contract_value_entry.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=(0, 20))

        ttk.Label(contract_frame, text="Quantity:").grid(row=0, column=2, sticky=tk.W, padx=(0, 5))
        self.quantity_var = tk.StringVar()
        quantity_entry = ttk.Entry(contract_frame, textvariable=self.quantity_var)
        quantity_entry.grid(row=0, column=3, sticky=(tk.W, tk.E))

        # Lead Time and Risk Level
        ttk.Label(contract_frame, text="Lead Time (days):").grid(row=1, column=0, sticky=tk.W, padx=(0, 5), pady=(10, 0))
        self.lead_time_var = tk.StringVar()
        lead_time_entry = ttk.Entry(contract_frame, textvariable=self.lead_time_var)
        lead_time_entry.grid(row=1, column=1, sticky=(tk.W, tk.E), padx=(0, 20), pady=(10, 0))

        ttk.Label(contract_frame, text="Risk Level:").grid(row=1, column=2, sticky=tk.W, padx=(0, 5), pady=(10, 0))
        self.risk_level_var = tk.StringVar()
        risk_combo = ttk.Combobox(contract_frame, textvariable=self.risk_level_var,
                                 values=self.risk_levels, state="readonly")
        risk_combo.grid(row=1, column=3, sticky=(tk.W, tk.E), pady=(10, 0))

        # Supplier Performance Section
        performance_frame = ttk.LabelFrame(parent, text="Supplier Performance Metrics", padding="10")
        performance_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        performance_frame.columnconfigure(1, weight=1)
        performance_frame.columnconfigure(3, weight=1)

        # Rating and Delivery Performance
        ttk.Label(performance_frame, text="Supplier Rating (1-5):").grid(row=0, column=0, sticky=tk.W, padx=(0, 5))
        self.supplier_rating_var = tk.StringVar()
        rating_entry = ttk.Entry(performance_frame, textvariable=self.supplier_rating_var)
        rating_entry.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=(0, 20))

        ttk.Label(performance_frame, text="Delivery Performance (0.6-1.0):").grid(row=0, column=2, sticky=tk.W, padx=(0, 5))
        self.delivery_performance_var = tk.StringVar()
        delivery_entry = ttk.Entry(performance_frame, textvariable=self.delivery_performance_var)
        delivery_entry.grid(row=0, column=3, sticky=(tk.W, tk.E))

        # Price Competitiveness and Relationship Score
        ttk.Label(performance_frame, text="Price Competitiveness (1-10):").grid(row=1, column=0, sticky=tk.W, padx=(0, 5), pady=(10, 0))
        self.price_competitiveness_var = tk.StringVar()
        price_entry = ttk.Entry(performance_frame, textvariable=self.price_competitiveness_var)
        price_entry.grid(row=1, column=1, sticky=(tk.W, tk.E), padx=(0, 20), pady=(10, 0))

        ttk.Label(performance_frame, text="Relationship Score (1-10):").grid(row=1, column=2, sticky=tk.W, padx=(0, 5), pady=(10, 0))
        self.relationship_score_var = tk.StringVar()
        relationship_entry = ttk.Entry(performance_frame, textvariable=self.relationship_score_var)
        relationship_entry.grid(row=1, column=3, sticky=(tk.W, tk.E), pady=(10, 0))

        # Additional fields
        ttk.Label(performance_frame, text="Strategic Importance (1-10):").grid(row=2, column=0, sticky=tk.W, padx=(0, 5), pady=(10, 0))
        self.strategic_importance_var = tk.StringVar()
        strategic_entry = ttk.Entry(performance_frame, textvariable=self.strategic_importance_var)
        strategic_entry.grid(row=2, column=1, sticky=(tk.W, tk.E), padx=(0, 20), pady=(10, 0))

        ttk.Label(performance_frame, text="Volume Discount Eligible:").grid(row=2, column=2, sticky=tk.W, padx=(0, 5), pady=(10, 0))
        self.volume_discount_var = tk.StringVar()
        volume_combo = ttk.Combobox(performance_frame, textvariable=self.volume_discount_var,
                                   values=['Yes', 'No'], state="readonly")
        volume_combo.grid(row=2, column=3, sticky=(tk.W, tk.E), pady=(10, 0))

    def create_buttons(self, parent):
        """Create action buttons"""
        button_frame = ttk.Frame(parent)
        button_frame.grid(row=4, column=0, columnspan=2, pady=(0, 20))

        predict_btn = ttk.Button(button_frame, text="Get Negotiation Recommendations", 
                               command=self.predict_negotiation, style='Accent.TButton')
        predict_btn.pack(side=tk.LEFT, padx=(0, 10))

        clear_btn = ttk.Button(button_frame, text="Clear All Fields", command=self.clear_fields)
        clear_btn.pack(side=tk.LEFT, padx=(0, 10))

        load_sample_btn = ttk.Button(button_frame, text="Load Sample Data", command=self.load_sample_data)
        load_sample_btn.pack(side=tk.LEFT)

    def create_results_frame(self, parent):
        """Create results display frame"""
        self.results_frame = ttk.LabelFrame(parent, text="Negotiation Recommendations", padding="10")
        self.results_frame.grid(row=5, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        self.results_frame.columnconfigure(0, weight=1)
        parent.rowconfigure(5, weight=1)

        # Results text widget with scrollbar
        text_frame = ttk.Frame(self.results_frame)
        text_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        text_frame.columnconfigure(0, weight=1)
        text_frame.rowconfigure(0, weight=1)

        self.results_text = tk.Text(text_frame, height=15, wrap=tk.WORD, font=('Arial', 10))
        scrollbar = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.results_text.yview)
        self.results_text.configure(yscrollcommand=scrollbar.set)

        self.results_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))

        self.results_frame.rowconfigure(0, weight=1)

    def validate_inputs(self):
        """Validate user inputs"""
        required_fields = {
            'Supplier': self.supplier_var.get(),
            'Category': self.category_var.get(),
            'Region': self.region_var.get(),
            'Contract Type': self.contract_type_var.get(),
            'Supplier Tier': self.supplier_tier_var.get(),
            'Market Condition': self.market_condition_var.get(),
            'Risk Level': self.risk_level_var.get(),
            'Contract Value': self.contract_value_var.get(),
            'Quantity': self.quantity_var.get(),
            'Lead Time': self.lead_time_var.get(),
            'Supplier Rating': self.supplier_rating_var.get(),
            'Delivery Performance': self.delivery_performance_var.get(),
            'Price Competitiveness': self.price_competitiveness_var.get(),
            'Relationship Score': self.relationship_score_var.get(),
            'Strategic Importance': self.strategic_importance_var.get(),
            'Volume Discount Eligible': self.volume_discount_var.get()
        }

        # Check for empty fields
        empty_fields = [field for field, value in required_fields.items() if not value.strip()]
        if empty_fields:
            messagebox.showerror("Validation Error", 
                               f"Please fill in the following fields: {', '.join(empty_fields)}")
            return False

        # Validate numeric fields
        try:
            contract_value = float(self.contract_value_var.get())
            quantity = int(self.quantity_var.get())
            lead_time = int(self.lead_time_var.get())
            supplier_rating = float(self.supplier_rating_var.get())
            delivery_performance = float(self.delivery_performance_var.get())
            price_competitiveness = float(self.price_competitiveness_var.get())
            relationship_score = float(self.relationship_score_var.get())
            strategic_importance = float(self.strategic_importance_var.get())

            # Range validations
            if not (1 <= supplier_rating <= 5):
                raise ValueError("Supplier Rating must be between 1 and 5")
            if not (0.6 <= delivery_performance <= 1.0):
                raise ValueError("Delivery Performance must be between 0.6 and 1.0")
            if not (1 <= price_competitiveness <= 10):
                raise ValueError("Price Competitiveness must be between 1 and 10")
            if not (1 <= relationship_score <= 10):
                raise ValueError("Relationship Score must be between 1 and 10")
            if not (1 <= strategic_importance <= 10):
                raise ValueError("Strategic Importance must be between 1 and 10")

        except ValueError as e:
            messagebox.showerror("Validation Error", f"Invalid input: {str(e)}")
            return False

        return True

    def predict_negotiation(self):
        """Make predictions and display recommendations"""
        if not self.validate_inputs():
            return

        try:
            # Prepare input data
            input_data = self.prepare_input_data()

            # Make predictions
            success_prob = self.success_model.predict([input_data])[0]
            savings_potential = self.savings_model.predict([input_data])[0]

            # Get negotiation strategy
            strategy = self.get_negotiation_strategy_for_input()

            # Display results
            self.display_results(success_prob, savings_potential, strategy, input_data)

        except Exception as e:
            messagebox.showerror("Prediction Error", f"An error occurred during prediction: {str(e)}")

    def prepare_input_data(self):
        """Prepare input data for ML prediction"""
        # Create a dictionary with input values
        input_dict = {}

        # Categorical variables - encode using fitted label encoders
        categorical_vars = {
            'supplier_name': self.supplier_var.get(),
            'category': self.category_var.get(),
            'region': self.region_var.get(),
            'contract_type': self.contract_type_var.get(),
            'supplier_tier': self.supplier_tier_var.get(),
            'market_condition': self.market_condition_var.get(),
            'risk_level': self.risk_level_var.get()
        }

        for var, value in categorical_vars.items():
            input_dict[var] = self.label_encoders[var].transform([value])[0]

        # Numerical variables
        input_dict['contract_value'] = float(self.contract_value_var.get())
        input_dict['quantity'] = int(self.quantity_var.get())
        input_dict['lead_time_days'] = int(self.lead_time_var.get())
        input_dict['supplier_rating'] = float(self.supplier_rating_var.get())
        input_dict['historical_delivery_performance'] = float(self.delivery_performance_var.get())
        input_dict['price_competitiveness_score'] = float(self.price_competitiveness_var.get())
        input_dict['relationship_score'] = float(self.relationship_score_var.get())
        input_dict['strategic_importance'] = float(self.strategic_importance_var.get())
        input_dict['volume_discount_eligible'] = 1 if self.volume_discount_var.get() == 'Yes' else 0

        # Set default values for missing fields
        input_dict['market_price_index'] = 1.0
        input_dict['negotiation_complexity'] = 5.0
        input_dict['supplier_financial_stability'] = 5.0
        input_dict['innovation_capability'] = 5.0

        # Return as array in correct order
        return [input_dict[col] for col in self.feature_columns]

    def get_negotiation_strategy_for_input(self):
        """Generate negotiation strategy based on input"""
        strategies = []

        if self.supplier_tier_var.get() == 'Strategic':
            strategies.append('Partnership Focus')
        elif float(self.contract_value_var.get()) > 500000:
            strategies.append('Value-Based Negotiation')

        if self.volume_discount_var.get() == 'Yes':
            strategies.append('Volume Leverage')

        if self.risk_level_var.get() == 'High':
            strategies.append('Risk Mitigation Focus')
        elif self.market_condition_var.get() == 'Volatile':
            strategies.append('Flexible Terms')

        if float(self.price_competitiveness_var.get()) < 5:
            strategies.append('Market Benchmarking')

        if float(self.relationship_score_var.get()) > 7:
            strategies.append('Collaborative Approach')
        elif float(self.relationship_score_var.get()) < 4:
            strategies.append('Competitive Bidding')

        if not strategies:
            strategies.append('Standard Negotiation')

        return ', '.join(strategies[:3])

    def display_results(self, success_prob, savings_potential, strategy, input_data):
        """Display prediction results"""
        self.results_text.delete(1.0, tk.END)

        # Format results
        contract_value = float(self.contract_value_var.get())
        potential_savings_amount = contract_value * savings_potential

        results = f"""
═══════════════════════════════════════════════════════════════════════════════
                           NEGOTIATION ANALYSIS RESULTS
═══════════════════════════════════════════════════════════════════════════════

📊 PREDICTION SUMMARY:
├─ Negotiation Success Probability: {success_prob:.1%}
├─ Potential Cost Savings: {savings_potential:.1%} (${potential_savings_amount:,.2f})
└─ Recommended Strategy: {strategy}

🎯 SUCCESS PROBABILITY INTERPRETATION:
"""

        if success_prob >= 0.8:
            results += "├─ EXCELLENT: Very high likelihood of successful negotiation\n"
            results += "├─ Recommendation: Pursue aggressive cost reduction targets\n"
            results += "└─ Focus on long-term partnership benefits\n"
        elif success_prob >= 0.6:
            results += "├─ GOOD: Favorable conditions for negotiation\n"
            results += "├─ Recommendation: Standard negotiation approach with moderate targets\n"
            results += "└─ Consider value-added services as alternatives to price cuts\n"
        elif success_prob >= 0.4:
            results += "├─ MODERATE: Mixed signals - prepare thoroughly\n"
            results += "├─ Recommendation: Focus on relationship building first\n"
            results += "└─ Have backup suppliers identified\n"
        else:
            results += "├─ CHALLENGING: Low probability of favorable outcome\n"
            results += "├─ Recommendation: Consider alternative suppliers\n"
            results += "└─ Focus on non-price terms if proceeding\n"

        results += f"""
💰 SAVINGS POTENTIAL ANALYSIS:
├─ Expected Savings Range: {max(0, savings_potential-0.02):.1%} - {min(0.25, savings_potential+0.02):.1%}
├─ Conservative Estimate: ${contract_value * max(0, savings_potential-0.02):,.2f}
├─ Optimistic Estimate: ${contract_value * min(0.25, savings_potential+0.02):,.2f}
└─ Risk-Adjusted Target: ${contract_value * savings_potential * success_prob:,.2f}

🎲 STRATEGY RECOMMENDATIONS:
"""

        strategies = strategy.split(', ')
        for i, strat in enumerate(strategies, 1):
            if strat == 'Partnership Focus':
                results += f"├─ {strat}: Emphasize long-term collaboration and mutual benefits\n"
            elif strat == 'Volume Leverage':
                results += f"├─ {strat}: Negotiate bulk discounts and volume commitments\n"
            elif strat == 'Risk Mitigation Focus':
                results += f"├─ {strat}: Address risk factors and implement safeguards\n"
            elif strat == 'Market Benchmarking':
                results += f"├─ {strat}: Use market data to justify pricing requests\n"
            elif strat == 'Collaborative Approach':
                results += f"├─ {strat}: Work together to find win-win solutions\n"
            elif strat == 'Competitive Bidding':
                results += f"├─ {strat}: Leverage competition to drive better terms\n"
            else:
                results += f"├─ {strat}: Standard negotiation protocols\n"

        results += """
📋 NEGOTIATION PREPARATION CHECKLIST:
├─ [ ] Research market benchmarks and competitor pricing
├─ [ ] Prepare alternative suppliers and BATNA (Best Alternative)
├─ [ ] Document supplier performance history and issues
├─ [ ] Define minimum acceptable terms and walk-away points
├─ [ ] Prepare value proposition and partnership benefits
├─ [ ] Schedule preliminary discussions to gauge flexibility
└─ [ ] Plan follow-up actions and timeline

⚠️  RISK FACTORS TO MONITOR:
"""

        # Add specific risk factors based on input
        risk_factors = []
        if float(self.supplier_rating_var.get()) < 3:
            risk_factors.append("Low supplier rating - quality concerns")
        if float(self.delivery_performance_var.get()) < 0.8:
            risk_factors.append("Poor delivery history - reliability issues")
        if self.risk_level_var.get() == 'High':
            risk_factors.append("High-risk category - implement additional safeguards")
        if float(self.relationship_score_var.get()) < 4:
            risk_factors.append("Weak relationship - may limit negotiation flexibility")
        if self.market_condition_var.get() == 'Volatile':
            risk_factors.append("Volatile market - prices may fluctuate rapidly")

        if risk_factors:
            for factor in risk_factors:
                results += f"├─ {factor}\n"
        else:
            results += "├─ No significant risk factors identified\n"

        results += """└─ Review and update risk assessment regularly

📈 NEXT STEPS:
├─ 1. Review and validate these recommendations with your team
├─ 2. Prepare negotiation materials and supporting documentation
├─ 3. Schedule initial discussions with supplier
├─ 4. Monitor market conditions and competitor activities
└─ 5. Execute negotiation plan and track outcomes

═══════════════════════════════════════════════════════════════════════════════
                              END OF ANALYSIS
═══════════════════════════════════════════════════════════════════════════════
"""

        self.results_text.insert(1.0, results)
        self.results_text.see(1.0)

    def clear_fields(self):
        """Clear all input fields"""
        variables = [
            self.supplier_var, self.category_var, self.region_var, self.contract_type_var,
            self.supplier_tier_var, self.market_condition_var, self.risk_level_var,
            self.contract_value_var, self.quantity_var, self.lead_time_var,
            self.supplier_rating_var, self.delivery_performance_var,
            self.price_competitiveness_var, self.relationship_score_var,
            self.strategic_importance_var, self.volume_discount_var
        ]

        for var in variables:
            var.set('')

        self.results_text.delete(1.0, tk.END)

    def load_sample_data(self):
        """Load sample data for testing"""
        # Get a random sample from the dataset
        sample = self.df.sample(1).iloc[0]

        self.supplier_var.set(sample['supplier_name'])
        self.category_var.set(sample['category'])
        self.region_var.set(sample['region'])
        self.contract_type_var.set(sample['contract_type'])
        self.supplier_tier_var.set(sample['supplier_tier'])
        self.market_condition_var.set(sample['market_condition'])
        self.risk_level_var.set(sample['risk_level'])
        self.contract_value_var.set(str(int(sample['contract_value'])))
        self.quantity_var.set(str(sample['quantity']))
        self.lead_time_var.set(str(sample['lead_time_days']))
        self.supplier_rating_var.set(str(sample['supplier_rating']))
        self.delivery_performance_var.set(str(sample['historical_delivery_performance']))
        self.price_competitiveness_var.set(str(sample['price_competitiveness_score']))
        self.relationship_score_var.set(str(sample['relationship_score']))
        self.strategic_importance_var.set(str(sample['strategic_importance']))
        self.volume_discount_var.set('Yes' if sample['volume_discount_eligible'] else 'No')

def main():
    """Main function to run the application"""
    root = tk.Tk()

    # Configure ttk style
    style = ttk.Style()
    style.theme_use('clam')  # You can try 'clam', 'alt', 'default', 'classic'

    # Configure custom style for accent button
    style.configure('Accent.TButton',
                   foreground='white',
                   background='#0078d4',
                   focuscolor='none')
    style.map('Accent.TButton',
              background=[('active', '#106ebe'),
                        ('pressed', '#005a9e')])

    app = NegotiationRecommenderApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
