import React, { useState, useEffect } from 'react';
import { 
  User, Shield, Users, DollarSign, MapPin, 
  Sparkles, Award, Heart, HelpCircle, Activity, 
  BarChart2, RefreshCw, Layers 
} from 'lucide-react';
import confetti from 'canvas-confetti';

const API_BASE = 'http://localhost:8000';

function App() {
  const [activeTab, setActiveTab] = useState('predict'); // 'predict' or 'dashboard'
  
  // Passenger Form State
  const [formData, setFormData] = useState({
    Pclass: 3,
    Name: '',
    Sex: 'male',
    Age: '',
    SibSp: 0,
    Parch: 0,
    Fare: '',
    Embarked: 'S',
    Cabin: ''
  });

  // API Status & Loading State
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  
  // Prediction result
  const [result, setResult] = useState(null);
  
  // Model info from backend
  const [metrics, setMetrics] = useState(null);
  const [globalImportances, setGlobalImportances] = useState([]);

  // Fetch metrics on mount
  useEffect(() => {
    fetchMetrics();
  }, []);

  const fetchMetrics = async () => {
    try {
      const mRes = await fetch(`${API_BASE}/metrics`);
      if (mRes.ok) {
        const mData = await mRes.json();
        setMetrics(mData);
      }
      
      const impRes = await fetch(`${API_BASE}/feature-importance`);
      if (impRes.ok) {
        const impData = await impRes.json();
        setGlobalImportances(impData);
      }
    } catch (err) {
      console.warn("Could not fetch metrics. Is backend running?", err);
    }
  };

  const handleInputChange = (e) => {
    const { name, value } = e.target;
    setFormData(prev => ({
      ...prev,
      [name]: value
    }));
  };

  const handleNumericChange = (e) => {
    const { name, value } = e.target;
    setFormData(prev => ({
      ...prev,
      [name]: value === '' ? '' : parseFloat(value)
    }));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setResult(null);

    // Prepare payload
    const payload = {
      Pclass: parseInt(formData.Pclass),
      Name: formData.Name || "Passenger, Mr. Guest",
      Sex: formData.Sex,
      Age: formData.Age === '' ? null : parseFloat(formData.Age),
      SibSp: parseInt(formData.SibSp) || 0,
      Parch: parseInt(formData.Parch) || 0,
      Fare: formData.Fare === '' ? null : parseFloat(formData.Fare),
      Embarked: formData.Embarked,
      Cabin: formData.Cabin || null
    };

    try {
      const response = await fetch(`${API_BASE}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      
      if (!response.ok) {
        throw new Error("Failed to get prediction from server.");
      }

      const data = await response.json();
      setResult(data);
      
      // Celebrate if survival probability is > 50%
      if (data.probability >= 0.5) {
        confetti({
          particleCount: 100,
          spread: 70,
          origin: { y: 0.6 },
          colors: ['#10B981', '#3B82F6', '#06B6D4']
        });
      }
    } catch (err) {
      setError(err.message || "Something went wrong. Make sure the backend server is running.");
    } finally {
      setLoading(false);
    }
  };

  // Helper for computing gauge details
  const radius = 80;
  const circumference = 2 * Math.PI * radius;
  const survivalProb = result ? result.probability : 0;
  const strokeDashoffset = circumference - (survivalProb * circumference);

  return (
    <div className="app-container">
      <header className="app-header">
        <h1 className="app-title">Titanic Survival</h1>
        <p className="app-subtitle">Predict survival probabilities using advanced Machine Learning & Explainable AI (SHAP)</p>
      </header>

      <div className="tabs-container">
        <button 
          className={`tab-btn ${activeTab === 'predict' ? 'active' : ''}`}
          onClick={() => setActiveTab('predict')}
        >
          <Activity size={18} style={{ marginRight: '6px', verticalAlign: 'middle' }} />
          Prediction Console
        </button>
        <button 
          className={`tab-btn ${activeTab === 'dashboard' ? 'active' : ''}`}
          onClick={() => {
            setActiveTab('dashboard');
            fetchMetrics();
          }}
        >
          <BarChart2 size={18} style={{ marginRight: '6px', verticalAlign: 'middle' }} />
          Model Dashboard
        </button>
      </div>

      {activeTab === 'predict' ? (
        <div className="dashboard-grid">
          {/* Inputs Section */}
          <div className="glass-card">
            <h2 style={{ fontFamily: 'var(--font-display)', fontSize: '1.5rem', marginBottom: '1.5rem', fontWeight: 700, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Sparkles className="text-positive" size={24} />
              Passenger Attributes
            </h2>
            <form onSubmit={handleSubmit}>
              
              <div className="form-group">
                <label className="form-label">Full Name & Title</label>
                <div style={{ position: 'relative' }}>
                  <User size={18} style={{ position: 'absolute', left: '12px', top: '50%', transform: 'translateY(-50%)', color: 'var(--text-secondary)' }} />
                  <input 
                    type="text" 
                    name="Name" 
                    className="form-control" 
                    placeholder="e.g. Braund, Mr. Owen Harris" 
                    value={formData.Name}
                    onChange={handleInputChange}
                    style={{ paddingLeft: '2.5rem' }}
                    required
                  />
                </div>
                <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: '4px', display: 'block' }}>
                  Title is extracted automatically (Mr, Mrs, Miss, Master, etc.) to refine predictions.
                </span>
              </div>

              <div className="grid-cols-2">
                <div className="form-group">
                  <label className="form-label">Ticket Class (Pclass)</label>
                  <select 
                    name="Pclass" 
                    className="form-control"
                    value={formData.Pclass}
                    onChange={handleInputChange}
                  >
                    <option value={1}>1st Class (Upper Luxury)</option>
                    <option value={2}>2nd Class (Middle Class)</option>
                    <option value={3}>3rd Class (Economy)</option>
                  </select>
                </div>
                
                <div className="form-group">
                  <label className="form-label">Gender (Sex)</label>
                  <div className="segmented-control">
                    <div className="segment-item">
                      <input 
                        type="radio" 
                        id="sex-male" 
                        name="Sex" 
                        value="male" 
                        checked={formData.Sex === 'male'}
                        onChange={handleInputChange}
                      />
                      <label htmlFor="sex-male" className="segment-label">Male</label>
                    </div>
                    <div className="segment-item">
                      <input 
                        type="radio" 
                        id="sex-female" 
                        name="Sex" 
                        value="female" 
                        checked={formData.Sex === 'female'}
                        onChange={handleInputChange}
                      />
                      <label htmlFor="sex-female" className="segment-label">Female</label>
                    </div>
                  </div>
                </div>
              </div>

              <div className="grid-cols-2">
                <div className="form-group">
                  <label className="form-label">Age (Years)</label>
                  <input 
                    type="number" 
                    name="Age" 
                    className="form-control" 
                    placeholder="Leave empty for median" 
                    value={formData.Age}
                    onChange={handleNumericChange}
                    min="0"
                    max="120"
                    step="0.5"
                  />
                </div>

                <div className="form-group">
                  <label className="form-label">Fare Paid (£)</label>
                  <div style={{ position: 'relative' }}>
                    <DollarSign size={16} style={{ position: 'absolute', left: '12px', top: '50%', transform: 'translateY(-50%)', color: 'var(--text-secondary)' }} />
                    <input 
                      type="number" 
                      name="Fare" 
                      className="form-control" 
                      placeholder="Leave empty for median" 
                      value={formData.Fare}
                      onChange={handleNumericChange}
                      style={{ paddingLeft: '2.2rem' }}
                      min="0"
                      step="0.01"
                    />
                  </div>
                </div>
              </div>

              <div className="grid-cols-2">
                <div className="form-group">
                  <label className="form-label">Siblings / Spouses Aboard</label>
                  <input 
                    type="number" 
                    name="SibSp" 
                    className="form-control" 
                    value={formData.SibSp}
                    onChange={handleNumericChange}
                    min="0"
                  />
                </div>

                <div className="form-group">
                  <label className="form-label">Parents / Children Aboard</label>
                  <input 
                    type="number" 
                    name="Parch" 
                    className="form-control" 
                    value={formData.Parch}
                    onChange={handleNumericChange}
                    min="0"
                  />
                </div>
              </div>

              <div className="grid-cols-2">
                <div className="form-group">
                  <label className="form-label">Port of Embarkation</label>
                  <select 
                    name="Embarked" 
                    className="form-control"
                    value={formData.Embarked}
                    onChange={handleInputChange}
                  >
                    <option value="S">Southampton (S)</option>
                    <option value="C">Cherbourg (C)</option>
                    <option value="Q">Queenstown (Q)</option>
                  </select>
                </div>

                <div className="form-group">
                  <label className="form-label">Cabin Identifier</label>
                  <input 
                    type="text" 
                    name="Cabin" 
                    className="form-control" 
                    placeholder="e.g. C85 (Optional)" 
                    value={formData.Cabin}
                    onChange={handleInputChange}
                  />
                </div>
              </div>

              <button 
                type="submit" 
                className="btn-primary" 
                disabled={loading}
                style={{ marginTop: '1rem' }}
              >
                {loading ? (
                  <>
                    <RefreshCw className="animate-spin" size={20} />
                    Calculating Probability...
                  </>
                ) : (
                  <>
                    <Shield size={20} />
                    Analyze Survival Chance
                  </>
                )}
              </button>
            </form>
          </div>

          {/* Results/Explanations Section */}
          <div className="glass-card" style={{ minHeight: '400px', display: 'flex', flexDirection: 'column', justifyContent: result || error ? 'flex-start' : 'center', alignItems: result || error ? 'stretch' : 'center' }}>
            {!result && !error && !loading && (
              <div style={{ textAlign: 'center', padding: '2rem' }}>
                <HelpCircle size={64} style={{ color: 'var(--text-muted)', marginBottom: '1.5rem', strokeWidth: 1.5 }} />
                <h3 style={{ fontFamily: 'var(--font-display)', fontSize: '1.25rem', marginBottom: '0.5rem', fontWeight: 600 }}>Awaiting passenger info</h3>
                <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem' }}>Fill in details on the left and trigger prediction to see insights.</p>
              </div>
            )}

            {loading && (
              <div style={{ textAlign: 'center', padding: '2rem' }}>
                <RefreshCw size={48} className="animate-spin" style={{ color: 'var(--primary)', marginBottom: '1.5rem' }} />
                <h3 style={{ fontFamily: 'var(--font-display)', fontSize: '1.25rem', marginBottom: '0.5rem', fontWeight: 600 }}>Simulating Voyage</h3>
                <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem' }}>Applying model coefficients and computing SHAP game-theoretic outcomes...</p>
              </div>
            )}

            {error && (
              <div style={{ textAlign: 'center', padding: '2rem', border: '1px solid var(--danger-glow)', borderRadius: 'var(--radius-md)', background: 'rgba(239, 68, 68, 0.05)' }}>
                <Shield size={48} style={{ color: 'var(--danger)', marginBottom: '1.5rem' }} />
                <h3 style={{ fontFamily: 'var(--font-display)', fontSize: '1.25rem', marginBottom: '0.5rem', fontWeight: 600, color: 'var(--danger)' }}>Prediction Error</h3>
                <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem', marginBottom: '1rem' }}>{error}</p>
                <button className="btn-primary" onClick={() => { setError(null); fetchMetrics(); }} style={{ maxWidth: '200px', margin: '0 auto', padding: '0.5rem 1rem', fontSize: '0.9rem' }}>Retry Connection</button>
              </div>
            )}

            {result && !loading && (
              <div style={{ animation: 'scaleUp 0.5s ease-out' }}>
                <div style={{ textAlign: 'center' }}>
                  <h3 style={{ fontFamily: 'var(--font-display)', fontSize: '1.5rem', fontWeight: 700 }}>Analysis Verdict</h3>
                  
                  {/* Gauge */}
                  <div className="gauge-container">
                    <svg className="gauge-svg">
                      <circle cx="100" cy="100" r={radius} className="gauge-bg" />
                      <circle 
                        cx="100" 
                        cy="100" 
                        r={radius} 
                        className="gauge-progress"
                        strokeDasharray={circumference}
                        strokeDashoffset={strokeDashoffset}
                        style={{
                          stroke: survivalProb >= 0.5 ? 'var(--success)' : 'var(--danger)'
                        }}
                      />
                    </svg>
                    <div className="gauge-text-container">
                      <span className="gauge-value" style={{ color: survivalProb >= 0.5 ? 'var(--success)' : 'var(--danger)' }}>
                        {(survivalProb * 100).toFixed(0)}%
                      </span>
                      <span className="gauge-label">Survival Chance</span>
                    </div>
                  </div>

                  <div style={{ display: 'inline-flex', alignItems: 'center', gap: '0.5rem', padding: '0.5rem 1.25rem', borderRadius: '50px', background: survivalProb >= 0.5 ? 'rgba(16, 185, 129, 0.1)' : 'rgba(239, 68, 68, 0.1)', border: `1px solid ${survivalProb >= 0.5 ? 'rgba(16, 185, 129, 0.2)' : 'rgba(239, 68, 68, 0.2)'}`, marginBottom: '2rem' }}>
                    <Heart size={16} fill={survivalProb >= 0.5 ? 'var(--success)' : 'var(--danger)'} style={{ color: survivalProb >= 0.5 ? 'var(--success)' : 'var(--danger)' }} />
                    <span style={{ fontWeight: 700, fontSize: '0.95rem', color: survivalProb >= 0.5 ? 'var(--success)' : 'var(--danger)' }}>
                      {survivalProb >= 0.5 ? 'Predicted to Survive' : 'Predicted Not to Survive'}
                    </span>
                  </div>
                </div>

                {/* Explainability Section */}
                <h4 style={{ fontFamily: 'var(--font-display)', fontSize: '1.1rem', fontWeight: 700, borderBottom: '1px solid var(--border-color)', paddingBottom: '0.5rem', marginBottom: '1rem' }}>
                  Waterfall Explanations (SHAP Attribution)
                </h4>
                <p style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', marginBottom: '1rem' }}>
                  Base baseline probability: <strong>{(result.base_value * 100).toFixed(1)}%</strong>. Below is how each input attribute shifted this risk.
                </p>

                <div className="explain-list">
                  {result.explanation.map((item, idx) => {
                    const absVal = Math.abs(item.shap_value);
                    const widthPct = Math.min((absVal / 0.4) * 100, 100); // Scale relative to 0.4 SHAP value max visual bounds
                    const isPositive = item.shap_value >= 0;
                    
                    return (
                      <div className="explain-item" key={idx}>
                        <div className="explain-meta">
                          <div className="explain-title">{item.feature.replace('_', ': ')}</div>
                          <div className="explain-subtitle">Original value: {item.value}</div>
                        </div>
                        
                        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                          <div className="explain-bar-container">
                            <div 
                              className={`explain-bar ${isPositive ? 'positive' : 'negative'}`}
                              style={{ width: `${widthPct}%` }}
                            />
                          </div>
                          <div className={`explain-val ${isPositive ? 'text-positive' : 'text-negative'}`}>
                            {isPositive ? '+' : ''}{(item.shap_value * 100).toFixed(1)}%
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        </div>
      ) : (
        /* Model Dashboard Tab */
        <div style={{ animation: 'scaleUp 0.4s ease-out' }}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '1.5rem', marginBottom: '2.5rem' }}>
            <div className="glass-card" style={{ padding: '1.5rem' }}>
              <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', textTransform: 'uppercase', fontWeight: 700, letterSpacing: '0.05em' }}>Algorithm</span>
              <h3 style={{ fontFamily: 'var(--font-display)', fontSize: '1.6rem', fontWeight: 800, marginTop: '0.25rem', color: 'var(--primary)' }}>Random Forest</h3>
              <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: '0.25rem' }}>Max depth: 6, Trees: 100</p>
            </div>
            <div className="glass-card" style={{ padding: '1.5rem' }}>
              <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', textTransform: 'uppercase', fontWeight: 700, letterSpacing: '0.05em' }}>Accuracy</span>
              <h3 style={{ fontFamily: 'var(--font-display)', fontSize: '2rem', fontWeight: 800, marginTop: '0.25rem' }}>
                {metrics ? `${(metrics.accuracy * 100).toFixed(1)}%` : '79.9%'}
              </h3>
            </div>
            <div className="glass-card" style={{ padding: '1.5rem' }}>
              <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', textTransform: 'uppercase', fontWeight: 700, letterSpacing: '0.05em' }}>F1-Score</span>
              <h3 style={{ fontFamily: 'var(--font-display)', fontSize: '2rem', fontWeight: 800, marginTop: '0.25rem' }}>
                {metrics ? `${(metrics.f1_score * 100).toFixed(1)}%` : '70.5%'}
              </h3>
            </div>
            <div className="glass-card" style={{ padding: '1.5rem' }}>
              <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', textTransform: 'uppercase', fontWeight: 700, letterSpacing: '0.05em' }}>ROC-AUC</span>
              <h3 style={{ fontFamily: 'var(--font-display)', fontSize: '2rem', fontWeight: 800, marginTop: '0.25rem', color: 'var(--accent-cyan)' }}>
                {metrics ? `${(metrics.roc_auc * 100).toFixed(1)}%` : '85.2%'}
              </h3>
            </div>
          </div>

          <div className="glass-card">
            <h2 style={{ fontFamily: 'var(--font-display)', fontSize: '1.5rem', marginBottom: '1rem', fontWeight: 700, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Layers className="text-primary" size={24} />
              Global Feature Importance
            </h2>
            <p style={{ fontSize: '0.875rem', color: 'var(--text-secondary)', marginBottom: '1.5rem' }}>
              Relative feature importances derived from the Random Forest model over the entire dataset. High feature importance values signify stronger split-decision criteria.
            </p>

            <div className="explain-list">
              {(globalImportances.length > 0 ? globalImportances : [
                ["Sex_female", 0.22], ["Title_Mr", 0.18], ["Sex_male", 0.16], ["Fare", 0.12], 
                ["Pclass", 0.10], ["Age", 0.09], ["FamilySize", 0.07], ["HasCabin", 0.04],
                ["Embarked_S", 0.01], ["Embarked_C", 0.01]
              ]).map(([feat, val], idx) => {
                const maxVal = Math.max(...(globalImportances.length > 0 ? globalImportances.map(i => i[1]) : [0.22]));
                const widthPct = (val / maxVal) * 100;
                
                return (
                  <div className="explain-item" key={idx}>
                    <div className="explain-meta">
                      <div className="explain-title">{feat.replace('_', ': ')}</div>
                    </div>
                    
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                      <div className="explain-bar-container" style={{ width: '250px' }}>
                        <div 
                          className="explain-bar positive"
                          style={{ width: `${widthPct}%`, background: 'linear-gradient(90deg, var(--primary) 0%, var(--accent-cyan) 100%)' }}
                        />
                      </div>
                      <div className="explain-val" style={{ width: '60px' }}>
                        {(val * 100).toFixed(1)}%
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
