
/**
 * Customer Churn Prediction - Prediction Result
 *
 * Purpose:
 * Displays the churn probability, prediction result,
 * and customer risk category returned by the backend.
 */

function PredictionResult({ result }) {
    if (!result) {
        return (
            <section className="panel empty-result">
                <h2>Prediction Result</h2>
                <p>
                    Submit customer information to see the
                    churn prediction here.
                </p>
            </section>
        );
    }

    const probability = Number(result.churn_probability);
    const percentage = Math.min(
        100,
        Math.max(0, probability * 100)
    );

    let riskLevel = "Low";
    let riskClass = "risk-low";

    if (percentage >= 65) {
        riskLevel = "High";
        riskClass = "risk-high";
    } else if (percentage >= 35) {
        riskLevel = "Medium";
        riskClass = "risk-medium";
    }

    return (
        <section className="panel">
            <div className="panel-heading">
                <div>
                    <h2>Prediction Result</h2>
                    <p>ML model assessment for this customer.</p>
                </div>
                <span className={`risk-badge ${riskClass}`}>
                    {riskLevel} Risk
                </span>
            </div>

            <div className="result-content">
                <div className="probability-section">
                    <span className="result-label">
                        Churn Probability
                    </span>

                    <div className="probability-value">
                        {percentage.toFixed(1)}%
                    </div>

                    <div className="progress-track">
                        <div
                            className={`progress-fill ${riskClass}`}
                            style={{ width: `${percentage}%` }}
                        />
                    </div>
                </div>

                <div className="result-details">
                    <div className="result-detail-card">
                        <span className="result-label">
                            Prediction
                        </span>
                        <strong>
                            {result.churn_prediction}
                        </strong>
                    </div>

                    <div className="result-detail-card">
                        <span className="result-label">
                            Risk Level
                        </span>
                        <strong>{riskLevel}</strong>
                    </div>
                </div>

                <div className="model-version">
                    Model Version:
                    <strong>{result.model_version}</strong>
                </div>
            </div>
        </section>
    );
}

export default PredictionResult;
