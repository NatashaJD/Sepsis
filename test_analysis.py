#!/usr/bin/env python3
"""
Simple test of the sepsis analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
try:
    plt.style.use('seaborn-v0_8')
except:
    try:
        plt.style.use('seaborn')
    except:
        pass
sns.set_palette("husl")

print("🏥 SEPSIS SURVIVAL PREDICTION ANALYSIS")
print("=" * 60)

# Load datasets
print("📊 Loading Sepsis Survival Datasets...")

try:
    primary_data = pd.read_csv(
        'Sepsis dataset/s41598-020-73558-3_sepsis_survival_dataset/s41598-020-73558-3_sepsis_survival_primary_cohort.csv'
    )
    study_data = pd.read_csv(
        'Sepsis dataset/s41598-020-73558-3_sepsis_survival_dataset/s41598-020-73558-3_sepsis_survival_study_cohort.csv'
    )
    validation_data = pd.read_csv(
        'Sepsis dataset/s41598-020-73558-3_sepsis_survival_dataset/s41598-020-73558-3_sepsis_survival_validation_cohort.csv'
    )
    
    # Add cohort identifier
    primary_data['cohort'] = 'primary'
    study_data['cohort'] = 'study'
    validation_data['cohort'] = 'validation'
    
    print(f"✅ Primary cohort: {len(primary_data):,} patients")
    print(f"✅ Study cohort: {len(study_data):,} patients")
    print(f"✅ Validation cohort: {len(validation_data):,} patients")
    
    # Combine datasets
    combined_data = pd.concat([primary_data, study_data, validation_data], ignore_index=True)
    
    print(f"\n📊 Combined Dataset:")
    print(f"  Total patients: {len(combined_data):,}")
    print(f"  Overall mortality rate: {(1 - combined_data['hospital_outcome_1alive_0dead'].mean())*100:.1f}%")
    
    # Clean and prepare data
    print("\n🧹 DATA CLEANING & PREPARATION")
    print("=" * 60)
    
    df = combined_data.copy()
    
    # Rename columns for clarity
    df = df.rename(columns={
        'sex_0male_1female': 'gender',
        'hospital_outcome_1alive_0dead': 'survived'
    })
    
    # Create additional features
    df['age_group'] = pd.cut(df['age_years'], 
                            bins=[0, 18, 35, 50, 65, 80, 100], 
                            labels=['<18', '18-35', '36-50', '51-65', '66-80', '>80'])
    
    df['mortality_risk'] = 1 - df['survived']  # 1 = died, 0 = survived
    
    print(f"✅ Data cleaned and prepared")
    print(f"Final dataset shape: {df.shape}")
    
    # Key insights
    print("\n🔍 KEY INSIGHTS:")
    print("-" * 50)
    
    total_patients = len(df)
    overall_mortality = df['mortality_risk'].mean()
    
    print(f"📊 Dataset Overview:")
    print(f"   • Total patients analyzed: {total_patients:,}")
    print(f"   • Overall mortality rate: {overall_mortality:.1%}")
    
    # Age insights
    avg_age_survived = df[df['survived'] == 1]['age_years'].mean()
    avg_age_died = df[df['survived'] == 0]['age_years'].mean()
    
    print(f"\n👥 Age Patterns:")
    print(f"   • Average age of survivors: {avg_age_survived:.1f} years")
    print(f"   • Average age of non-survivors: {avg_age_died:.1f} years")
    print(f"   • Age difference: {avg_age_died - avg_age_survived:.1f} years higher in non-survivors")
    
    # Gender insights
    male_mortality = df[df['gender'] == 0]['mortality_risk'].mean()
    female_mortality = df[df['gender'] == 1]['mortality_risk'].mean()
    
    print(f"\n⚥ Gender Patterns:")
    print(f"   • Male mortality rate: {male_mortality:.1%}")
    print(f"   • Female mortality rate: {female_mortality:.1%}")
    
    # Age group insights
    elderly_mortality = df[df['age_years'] >= 65]['mortality_risk'].mean()
    young_mortality = df[df['age_years'] < 65]['mortality_risk'].mean()
    
    print(f"\n🎂 Age Group Risk:")
    print(f"   • Elderly (≥65) mortality rate: {elderly_mortality:.1%}")
    print(f"   • Younger (<65) mortality rate: {young_mortality:.1%}")
    print(f"   • Risk ratio (elderly/young): {elderly_mortality/young_mortality:.1f}x")
    
    # Create basic visualizations
    print("\n📊 Creating Basic Visualizations...")
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Sepsis Survival Analysis - Key Findings', fontsize=16, fontweight='bold')
    
    # 1. Age distribution by outcome
    axes[0, 0].hist(df[df['survived'] == 1]['age_years'], alpha=0.7, label='Survived', bins=30, color='green')
    axes[0, 0].hist(df[df['survived'] == 0]['age_years'], alpha=0.7, label='Died', bins=30, color='red')
    axes[0, 0].set_xlabel('Age (years)')
    axes[0, 0].set_title('Age Distribution by Survival Outcome')
    axes[0, 0].legend()
    
    # 2. Mortality by age group
    age_mortality = df.groupby('age_group')['mortality_risk'].mean()
    bars = axes[0, 1].bar(range(len(age_mortality)), age_mortality.values, 
                         color=['lightgreen', 'yellow', 'orange', 'red', 'darkred', 'maroon'])
    axes[0, 1].set_xticks(range(len(age_mortality)))
    axes[0, 1].set_xticklabels(age_mortality.index, rotation=45)
    axes[0, 1].set_title('Mortality Rate by Age Group')
    axes[0, 1].set_ylabel('Mortality Rate')
    
    # Add value labels on bars
    for i, bar in enumerate(bars):
        height = bar.get_height()
        axes[0, 1].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.1%}', ha='center', va='bottom', fontsize=8)
    
    # 3. Gender comparison
    gender_mortality = [male_mortality, female_mortality]
    axes[1, 0].bar(['Male', 'Female'], gender_mortality, color=['lightblue', 'pink'])
    axes[1, 0].set_title('Mortality Rate by Gender')
    axes[1, 0].set_ylabel('Mortality Rate')
    
    # Add value labels
    for i, v in enumerate(gender_mortality):
        axes[1, 0].text(i, v + 0.005, f'{v:.1%}', ha='center', va='bottom')
    
    # 4. Risk factors comparison
    risk_factors = [
        overall_mortality,
        elderly_mortality,
        male_mortality,
        df[df['episode_number'] > 1]['mortality_risk'].mean()
    ]
    labels = ['Overall', 'Age ≥65', 'Male', 'Multiple\nEpisodes']
    colors = ['gray', 'orange', 'lightblue', 'purple']
    bars = axes[1, 1].bar(labels, risk_factors, color=colors)
    axes[1, 1].set_title('Risk Factors Comparison')
    axes[1, 1].set_ylabel('Mortality Rate')
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        axes[1, 1].text(bar.get_x() + bar.get_width()/2., height + 0.005,
                       f'{height:.1%}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('sepsis_basic_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Simple predictive modeling
    print("\n🤖 BASIC PREDICTIVE MODELING")
    print("=" * 60)
    
    # Prepare features and target
    feature_columns = ['age_years', 'gender', 'episode_number']
    X = df[feature_columns]
    y = df['mortality_risk']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set: {len(X_train):,} patients")
    print(f"Test set: {len(X_test):,} patients")
    
    # Train Random Forest model
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = rf_model.predict(X_test)
    y_pred_proba = rf_model.predict_proba(X_test)[:, 1]
    
    # Evaluate model
    auc_score = roc_auc_score(y_test, y_pred_proba)
    
    print(f"\n🏆 Model Performance:")
    print(f"   AUC Score: {auc_score:.3f}")
    
    # Feature importance
    importances = rf_model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'feature': feature_columns,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    print(f"\n🎯 Feature Importance:")
    for _, row in feature_importance_df.iterrows():
        print(f"   {row['feature']}: {row['importance']:.3f}")
    
    # Create model evaluation plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    im = ax1.imshow(cm, interpolation='nearest', cmap='Blues')
    ax1.figure.colorbar(im, ax=ax1)
    ax1.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=['Survived', 'Died'],
           yticklabels=['Survived', 'Died'],
           title='Confusion Matrix',
           ylabel='Actual',
           xlabel='Predicted')
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax1.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    ax2.plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {auc_score:.3f})')
    ax2.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
    ax2.set_xlabel('False Positive Rate')
    ax2.set_ylabel('True Positive Rate')
    ax2.set_title('ROC Curve')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('sepsis_model_evaluation.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\n" + "="*60)
    print("🎉 ANALYSIS COMPLETE!")
    print("="*60)
    print("Generated files:")
    print("• sepsis_basic_analysis.png - Key findings visualization")
    print("• sepsis_model_evaluation.png - Model performance metrics")
    print("\n✅ Basic sepsis survival analysis completed successfully!")
    
except Exception as e:
    print(f"❌ Error during analysis: {e}")
    import traceback
    traceback.print_exc()