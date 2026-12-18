
/**
 * Customer Churn Prediction - Prediction History
 *
 * Purpose:
 * Displays recent customer predictions in a table,
 * including customer ID, churn probability, prediction,
 * model version, and prediction date.
 */

function PredictionHistory({
    predictions = [],
    loading = false,
    onRefresh
}) {
    function getRiskClass(probability) {
        const percentage = Number(probability) * 100;

        if (percentage >= 65) {
            return "risk-high";
        }

        if (percentage >= 35) {
            return "risk-medium";
        }

        return "risk-low";
    }

    function formatDate(dateValue) {
        if (!dateValue) {
            return "—";
        }

        const date = new Date(dateValue);

        if (Number.isNaN(date.getTime())) {
            return "—";
        }

        return date.toLocaleString();
    }

    return (
        <section className="panel history-panel">
            <div className="panel-heading">
                <div>
                    <h2>Prediction History</h2>
                    <p>Recently predicted customer records.</p>
                </div>

                <button
                    type="button"
                    className="button button-secondary"
                    onClick={onRefresh}
                    disabled={loading}
                >
                    {loading ? "Loading..." : "Refresh"}
                </button>
            </div>

            {loading && predictions.length === 0 ? (
                <p className="empty-message">
                    Loading prediction history...
                </p>
            ) : predictions.length === 0 ? (
                <p className="empty-message">
                    No prediction records available yet.
                </p>
            ) : (
                <div className="table-wrapper">
                    <table>
                        <thead>
                            <tr>
                                <th>Customer ID</th>
                                <th>Tenure</th>
                                <th>Probability</th>
                                <th>Prediction</th>
                                <th>Risk</th>
                                <th>Model Version</th>
                                <th>Date</th>
                            </tr>
                        </thead>

                        <tbody>
                            {predictions.map((item) => (
                                <tr key={item.id}>
                                    <td>
                                        {item.customer_id || "—"}
                                    </td>

                                    <td>
                                        {item.input_data?.tenure_months ??
                                            "—"}
                                    </td>

                                    <td>
                                        {(
                                            Number(item.churn_probability) *
                                            100
                                        ).toFixed(1)}%
                                    </td>

                                    <td>
                                        <strong>
                                            {item.churn_prediction}
                                        </strong>
                                    </td>

                                    <td>
                                        <span
                                            className={`risk-badge ${getRiskClass(
                                                item.churn_probability
                                            )}`}
                                        >
                                            {getRiskClass(
                                                item.churn_probability
                                            ).replace("risk-", "")}
                                        </span>
                                    </td>

                                    <td>{item.model_version}</td>

                                    <td>
                                        {formatDate(item.created_at)}
                                    </td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
            )}
        </section>
    );
}

export default PredictionHistory;
