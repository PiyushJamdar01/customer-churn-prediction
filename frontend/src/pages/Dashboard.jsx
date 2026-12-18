
/**
 * Customer Churn Prediction - Dashboard
 *
 * Purpose:
 * Main dashboard that connects all frontend components
 * with the FastAPI backend.
 *
 * Features:
 * 1. Displays backend and model health.
 * 2. Accepts customer information.
 * 3. Generates churn predictions.
 * 4. Displays prediction results.
 * 5. Displays recent prediction history.
 * 6. Supports model retraining using CSV upload.
 */

import { useEffect, useState } from "react";

import CustomerForm from "../components/CustomerForm";
import PredictionResult from "../components/PredictionResult";
import PredictionHistory from "../components/PredictionHistory";

import {
    getHealth,
    getModelInfo,
    predictCustomer,
    getPredictionHistory,
    trainModel
} from "../services/api";


function Dashboard() {
    const [health, setHealth] = useState(null);
    const [modelInfo, setModelInfo] = useState(null);

    const [predictions, setPredictions] = useState([]);
    const [predictionResult, setPredictionResult] = useState(null);

    const [loadingPrediction, setLoadingPrediction] = useState(false);
    const [loadingHistory, setLoadingHistory] = useState(false);
    const [loadingTraining, setLoadingTraining] = useState(false);

    const [error, setError] = useState("");
    const [modelError, setModelError] = useState("");
    const [trainingMessage, setTrainingMessage] = useState("");

    const [selectedFile, setSelectedFile] = useState(null);


    // --------------------------------------------------------
    // 1. Load backend health information
    // --------------------------------------------------------

    async function loadHealth() {
        try {
            const data = await getHealth();
            setHealth(data);
        } catch (err) {
            setHealth(null);
            setError(err.message);
        }
    }


    // --------------------------------------------------------
    // 2. Load model information
    // --------------------------------------------------------

    async function loadModelInfo() {
        try {
            const data = await getModelInfo();
            setModelInfo(data);
            setModelError("");
        } catch (err) {
            setModelInfo(null);
            setModelError(err.message);
        }
    }


    // --------------------------------------------------------
    // 3. Load prediction history
    // --------------------------------------------------------

    async function loadHistory() {
        setLoadingHistory(true);

        try {
            const data = await getPredictionHistory(10);
            setPredictions(data.predictions || []);
        } catch (err) {
            setError(err.message);
        } finally {
            setLoadingHistory(false);
        }
    }


    // --------------------------------------------------------
    // 4. Load dashboard information
    // --------------------------------------------------------

    async function loadDashboard() {
        await Promise.all([
            loadHealth(),
            loadModelInfo(),
            loadHistory()
        ]);
    }


    // Load data when the dashboard first opens.
    useEffect(() => {
        loadDashboard();
    }, []);


    // --------------------------------------------------------
    // 5. Handle customer churn prediction
    // --------------------------------------------------------

    async function handlePrediction(customerData) {
        setLoadingPrediction(true);
        setError("");
        setPredictionResult(null);

        try {
            const result = await predictCustomer(customerData);

            setPredictionResult(result);

            // Refresh history after saving a prediction.
            await Promise.all([
                loadHistory(),
                loadHealth()
            ]);

        } catch (err) {
            setError(err.message);
        } finally {
            setLoadingPrediction(false);
        }
    }


    // --------------------------------------------------------
    // 6. Handle CSV model training
    // --------------------------------------------------------

    async function handleTraining(event) {
        event.preventDefault();

        if (!selectedFile) {
            setTrainingMessage("Please select a CSV file first.");
            return;
        }

        setLoadingTraining(true);
        setTrainingMessage("");
        setError("");

        try {
            const result = await trainModel(selectedFile);

            setTrainingMessage(
                `Training successful! New model: ${result.model_version}`
            );

            setSelectedFile(null);

            // Refresh model information after training.
            await Promise.all([
                loadHealth(),
                loadModelInfo()
            ]);

        } catch (err) {
            setTrainingMessage(`Training failed: ${err.message}`);
        } finally {
            setLoadingTraining(false);
        }
    }


    // --------------------------------------------------------
    // 7. Dashboard UI
    // --------------------------------------------------------

    return (
        <main className="dashboard-container">

            {/* Dashboard Header */}
            <header className="dashboard-header">
                <div>
                    <p className="eyebrow">
                        BLUEWAVE BROADBAND
                    </p>

                    <h1>Customer Churn Dashboard</h1>

                    <p className="header-description">
                        Monitor customer churn risk and manage
                        retention decisions using machine learning.
                    </p>
                </div>

                <button
                    className="button button-secondary"
                    onClick={loadDashboard}
                    type="button"
                >
                    Refresh Dashboard
                </button>
            </header>


            {/* Backend and Model Status */}
            <section className="status-grid">

                <div className="status-card">
                    <span className="status-label">
                        Backend Status
                    </span>

                    <strong className={
                        health?.status === "healthy"
                            ? "status-online"
                            : "status-offline"
                    }>
                        {health?.status === "healthy"
                            ? "Connected"
                            : "Unavailable"}
                    </strong>

                    <span className="status-description">
                        FastAPI service
                    </span>
                </div>


                <div className="status-card">
                    <span className="status-label">
                        ML Model Status
                    </span>

                    <strong className={
                        health?.model_loaded
                            ? "status-online"
                            : "status-offline"
                    }>
                        {health?.model_loaded
                            ? "Loaded"
                            : "Not Loaded"}
                    </strong>

                    <span className="status-description">
                        {health?.model_version || "Model unavailable"}
                    </span>
                </div>


                <div className="status-card">
                    <span className="status-label">
                        Selected Model
                    </span>

                    <strong>
                        {modelInfo?.model_type || "Unavailable"}
                    </strong>

                    <span className="status-description">
                        {modelInfo?.model_version || "No version available"}
                    </span>
                </div>

            </section>


            {/* Error Message */}
            {error && (
                <div className="alert alert-error">
                    {error}
                </div>
            )}


            {/* Model Information */}
            {modelError && (
                <div className="alert alert-warning">
                    Model information unavailable: {modelError}
                </div>
            )}

            {modelInfo && (
                <section className="panel model-panel">
                    <div className="panel-heading">
                        <div>
                            <h2>Model Performance</h2>
                            <p>Current model validation metrics.</p>
                        </div>
                    </div>

                    <div className="metrics-grid">
                        {Object.entries(
                            modelInfo.validation_metrics || {}
                        ).map(([name, value]) => (
                            <div className="metric-card" key={name}>
                                <span>{name.replaceAll("_", " ")}</span>
                                <strong>
                                    {(Number(value) * 100).toFixed(1)}%
                                </strong>
                            </div>
                        ))}
                    </div>

                    <p className="model-date">
                        Training Date: {modelInfo.training_date || "Unknown"}
                    </p>
                </section>
            )}


            {/* Customer Form and Prediction Result */}
            <div className="dashboard-grid">

                <CustomerForm
                    onSubmit={handlePrediction}
                    loading={loadingPrediction}
                />

                <PredictionResult
                    result={predictionResult}
                />

            </div>


            {/* CSV Training Section */}
            <section className="panel">
                <div className="panel-heading">
                    <div>
                        <h2>Retrain ML Model</h2>
                        <p>
                            Upload a CSV file to train and update
                            the active churn prediction model.
                        </p>
                    </div>
                </div>

                <form onSubmit={handleTraining}>
                    <div className="upload-section">
                        <input
                            type="file"
                            accept=".csv,text/csv"
                            onChange={(event) =>
                                setSelectedFile(
                                    event.target.files?.[0] || null
                                )
                            }
                            disabled={loadingTraining}
                        />

                        <button
                            type="submit"
                            className="button button-primary"
                            disabled={loadingTraining || !selectedFile}
                        >
                            {loadingTraining
                                ? "Training Model..."
                                : "Upload and Train"}
                        </button>
                    </div>
                </form>

                {trainingMessage && (
                    <p className="training-message">
                        {trainingMessage}
                    </p>
                )}
            </section>


            {/* Prediction History */}
            <PredictionHistory
                predictions={predictions}
                loading={loadingHistory}
                onRefresh={loadHistory}
            />


            {/* Dashboard Footer */}
            <footer className="dashboard-footer">
                Customer Churn Prediction System · Powered by
                FastAPI, React and Machine Learning
            </footer>

        </main>
    );
}

export default Dashboard;
