import { useCallback, useEffect, useState } from "react";
import { AlertCircle, Loader2, RefreshCw } from "lucide-react";
import {
  API_BASE_URL,
  getHealth,
  getMetadata,
  getMetrics,
  predictStudent,
} from "./api/client";
import BatchUploadPanel from "./components/BatchUploadPanel";
import Layout from "./components/Layout";
import ModelComparisonPanel from "./components/ModelComparisonPanel";
import PredictionForm from "./components/PredictionForm";
import RiskResultCard from "./components/RiskResultCard";

export default function App() {
  const [activeTab, setActiveTab] = useState("predict");
  const [health, setHealth] = useState(null);
  const [metadata, setMetadata] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [loadingInit, setLoadingInit] = useState(true);
  const [apiError, setApiError] = useState("");

  const [mode, setMode] = useState("early");
  const [formValues, setFormValues] = useState({});
  const [predictionResult, setPredictionResult] = useState(null);
  const [isPredicting, setIsPredicting] = useState(false);
  const [predictError, setPredictError] = useState("");

  const loadInitialData = useCallback(async () => {
    setLoadingInit(true);
    setApiError("");
    try {
      const [h, meta, met] = await Promise.all([
        getHealth(),
        getMetadata(),
        getMetrics(),
      ]);
      setHealth(h);
      setMetadata(meta);
      setMetrics(met);
      setFormValues({ ...meta.defaults });
    } catch (err) {
      setApiError(
        `Could not reach backend API at ${API_BASE_URL}. Make sure FastAPI is running (${err.message}).`
      );
    } finally {
      setLoadingInit(false);
    }
  }, []);

  useEffect(() => {
    loadInitialData();
  }, [loadInitialData]);

  const handleFieldChange = (name, value) => {
    setFormValues((prev) => ({ ...prev, [name]: value }));
  };

  const handleModeChange = (nextMode) => {
    setMode(nextMode);
    setPredictError("");
    setPredictionResult(null);
  };

  const handleReset = () => {
    if (!metadata) return;
    setFormValues({ ...metadata.defaults });
    setPredictionResult(null);
    setPredictError("");
  };

  const runPrediction = useCallback(
    async (targetMode, studentData) => {
      if (!metadata) return;
      setIsPredicting(true);
      setPredictError("");
      try {
        const modeFields = metadata.modes[targetMode].features;
        const payload = {};
        for (const field of modeFields) {
          payload[field] =
            studentData[field] !== undefined ? studentData[field] : metadata.defaults[field];
        }
        const res = await predictStudent(targetMode, payload);
        setPredictionResult(res);
      } catch (err) {
        setPredictError(err.message || "Prediction request failed.");
      } finally {
        setIsPredicting(false);
      }
    },
    [metadata]
  );

  const handleLoadProfile = (profileKey) => {
    const profile = metadata?.sample_profiles?.[profileKey]?.student;
    if (!profile) return;
    const merged = { ...metadata.defaults, ...profile };
    setFormValues(merged);
    runPrediction(mode, merged);
  };

  const handleSubmit = () => {
    runPrediction(mode, formValues);
  };

  return (
    <Layout
      activeTab={activeTab}
      onTabChange={setActiveTab}
      health={health}
      apiError={apiError}
    >
      {apiError && (
        <div
          role="alert"
          className="mb-6 rounded-xl bg-rose-50 border border-rose-200 p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3"
        >
          <div className="flex items-start gap-2.5 text-sm text-rose-800">
            <AlertCircle className="h-5 w-5 shrink-0 mt-0.5" />
            <div>
              <p className="font-semibold">Backend Connection Unavailable</p>
              <p className="text-xs text-rose-700 mt-0.5">{apiError}</p>
            </div>
          </div>
          <button
            type="button"
            onClick={loadInitialData}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-white border border-rose-300 text-rose-700 hover:bg-rose-100 self-start sm:self-center cursor-pointer shrink-0"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Retry Connection
          </button>
        </div>
      )}

      {loadingInit ? (
        <div className="py-24 flex flex-col items-center justify-center text-slate-500">
          <Loader2 className="h-8 w-8 animate-spin text-indigo-600 mb-3" />
          <p className="text-sm font-medium">Loading models &amp; metadata...</p>
        </div>
      ) : (
        <>
          {activeTab === "predict" && (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
              <div className="lg:col-span-6">
                <PredictionForm
                  metadata={metadata}
                  mode={mode}
                  onModeChange={handleModeChange}
                  formValues={formValues}
                  onFieldChange={handleFieldChange}
                  onLoadProfile={handleLoadProfile}
                  onReset={handleReset}
                  onSubmit={handleSubmit}
                  isPredicting={isPredicting}
                  error={predictError}
                />
              </div>
              <div className="lg:col-span-6 lg:sticky lg:top-32">
                <RiskResultCard
                  result={predictionResult}
                  isPredicting={isPredicting}
                />
              </div>
            </div>
          )}

          {activeTab === "insights" && (
            <ModelComparisonPanel metrics={metrics} />
          )}

          {activeTab === "batch" && <BatchUploadPanel metadata={metadata} />}
        </>
      )}
    </Layout>
  );
}
