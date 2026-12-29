import { useState } from "react";
import {
  AlertCircle,
  ChevronDown,
  ChevronUp,
  Loader2,
  RotateCcw,
  Sparkles,
  UserCheck,
  UserX,
} from "lucide-react";

const YES_NO_PILL_FIELDS = new Set(["higher", "schoolsup", "internet", "paid"]);

function formatOptionLabel(fdef, rawVal) {
  const key = String(rawVal);
  if (fdef.value_labels && fdef.value_labels[key]) {
    return fdef.value_labels[key];
  }
  return key;
}

function FieldControl({ fdef, value, onChange }) {
  const { name, label, description, type, min, max, step, options, value_labels } = fdef;

  // Grade sliders (G1 / G2) and absences slider
  if (type === "numeric" && (name === "G1" || name === "G2" || name === "absences")) {
    const numVal = value ?? fdef.default;
    const isGrade = name === "G1" || name === "G2";
    const sliderMax = name === "absences" ? Math.min(max, 60) : max;
    return (
      <div className="space-y-1.5">
        <div className="flex items-center justify-between">
          <label htmlFor={`field-${name}`} className="text-sm font-medium text-slate-700">
            {label}
          </label>
          <span
            className={`text-sm font-semibold tabular-nums px-2 py-0.5 rounded-md ${
              isGrade
                ? Number(numVal) < 10
                  ? "bg-rose-50 text-rose-700"
                  : "bg-emerald-50 text-emerald-700"
                : "bg-slate-100 text-slate-700"
            }`}
          >
            {numVal}
            {isGrade ? " / 20" : ""}
          </span>
        </div>
        <div className="flex items-center gap-3">
          <input
            id={`field-${name}`}
            type="range"
            min={min}
            max={sliderMax}
            step={step || 1}
            value={Math.min(Number(numVal), sliderMax)}
            onChange={(e) => onChange(name, Number(e.target.value))}
            className="flex-1 h-2 bg-slate-200 rounded-lg cursor-pointer"
          />
          <input
            type="number"
            min={min}
            max={max}
            step={step || 1}
            value={numVal}
            onChange={(e) => {
              const parsed = Number(e.target.value);
              if (!Number.isNaN(parsed)) {
                onChange(name, Math.max(min, Math.min(max, parsed)));
              }
            }}
            aria-label={`${label} numeric value`}
            className="w-16 rounded-lg border border-slate-300 bg-white px-2 py-1 text-sm text-right tabular-nums focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
          />
        </div>
        {description && <p className="text-xs text-slate-500">{description}</p>}
      </div>
    );
  }

  // Tactile Yes / No segmented control for high-impact binary fields
  if (
    type === "categorical" &&
    YES_NO_PILL_FIELDS.has(name) &&
    options?.length === 2
  ) {
    return (
      <div className="space-y-1.5">
        <span className="block text-sm font-medium text-slate-700">{label}</span>
        <div className="grid grid-cols-2 gap-1.5 bg-slate-100 p-1 rounded-lg">
          {options.map((opt) => {
            const active = String(value) === String(opt);
            return (
              <button
                key={opt}
                type="button"
                onClick={() => onChange(name, opt)}
                className={`py-1.5 px-2.5 rounded-md text-xs font-medium transition-all cursor-pointer ${
                  active
                    ? "bg-white text-indigo-700 shadow-sm ring-1 ring-slate-200"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {formatOptionLabel(fdef, opt)}
              </button>
            );
          })}
        </div>
        {description && <p className="text-xs text-slate-500">{description}</p>}
      </div>
    );
  }

  // Numeric fields with discrete value labels (e.g., studytime, Medu, Fedu, goout, failures)
  if (type === "numeric") {
    const hasLabels = value_labels && Object.keys(value_labels).length > 0;
    const isSmallScale = max - min <= 5;
    if (hasLabels || isSmallScale) {
      const choices = [];
      for (let v = min; v <= max; v += step || 1) {
        choices.push(v);
      }
      return (
        <div className="space-y-1.5">
          <label htmlFor={`field-${name}`} className="block text-sm font-medium text-slate-700">
            {label}
          </label>
          <select
            id={`field-${name}`}
            value={value ?? fdef.default}
            onChange={(e) => onChange(name, Number(e.target.value))}
            className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
          >
            {choices.map((choice) => (
              <option key={choice} value={choice}>
                {name === "failures"
                  ? choice === 3
                    ? "3 or more past failures"
                    : choice === 0
                      ? "0 past failures"
                      : `${choice} past failure${choice > 1 ? "s" : ""}`
                  : formatOptionLabel(fdef, choice)}
              </option>
            ))}
          </select>
          {description && <p className="text-xs text-slate-500">{description}</p>}
        </div>
      );
    }

    return (
      <div className="space-y-1.5">
        <label htmlFor={`field-${name}`} className="block text-sm font-medium text-slate-700">
          {label}
        </label>
        <input
          id={`field-${name}`}
          type="number"
          min={min}
          max={max}
          step={step || 1}
          value={value ?? fdef.default}
          onChange={(e) => {
            const parsed = Number(e.target.value);
            if (!Number.isNaN(parsed)) onChange(name, parsed);
          }}
          className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 tabular-nums focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
        />
        {description && <p className="text-xs text-slate-500">{description}</p>}
      </div>
    );
  }

  // Standard categorical select
  return (
    <div className="space-y-1.5">
      <label htmlFor={`field-${name}`} className="block text-sm font-medium text-slate-700">
        {label}
      </label>
      <select
        id={`field-${name}`}
        value={value ?? fdef.default}
        onChange={(e) => onChange(name, e.target.value)}
        className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
      >
        {(options || []).map((opt) => (
          <option key={opt} value={opt}>
            {formatOptionLabel(fdef, opt)}
          </option>
        ))}
      </select>
      {description && <p className="text-xs text-slate-500">{description}</p>}
    </div>
  );
}

export default function PredictionForm({
  metadata,
  mode,
  onModeChange,
  formValues,
  onFieldChange,
  onLoadProfile,
  onReset,
  onSubmit,
  isPredicting,
  error,
}) {
  const [showOptional, setShowOptional] = useState(false);

  if (!metadata) return null;

  const modeMeta = metadata.modes[mode];
  const coreFeatures = modeMeta.core_features || [];
  const optionalFeatures = modeMeta.optional_features || [];
  const gradeFields = coreFeatures.filter((f) => f === "G1" || f === "G2");
  const nonGradeCore = coreFeatures.filter((f) => f !== "G1" && f !== "G2");

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        onSubmit();
      }}
      className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden"
    >
      {/* Top control bar */}
      <div className="p-5 border-b border-slate-200 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Student Profile Input
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Choose a prediction stage and adjust key academic indicators.
            </p>
          </div>
          <button
            type="button"
            onClick={onReset}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 hover:text-slate-900 self-start sm:self-center cursor-pointer"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset Defaults
          </button>
        </div>

        {/* Mode Segmented Toggle */}
        <div
          className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 bg-slate-100 p-1 rounded-xl"
          role="group"
          aria-label="Prediction mode"
        >
          <button
            type="button"
            onClick={() => onModeChange("early")}
            className={`py-2 px-3 rounded-lg text-sm font-medium transition-all cursor-pointer text-center ${
              mode === "early"
                ? "bg-white text-indigo-700 shadow-sm ring-1 ring-slate-200"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Early Warning (No Prior Grades)
          </button>
          <button
            type="button"
            onClick={() => onModeChange("midterm")}
            className={`py-2 px-3 rounded-lg text-sm font-medium transition-all cursor-pointer text-center ${
              mode === "midterm"
                ? "bg-white text-teal-700 shadow-sm ring-1 ring-slate-200"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Mid-Semester (With G1 &amp; G2)
          </button>
        </div>

        {/* Quick-fill demo profile buttons */}
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-slate-500 mr-1">Quick Demo:</span>
          <button
            type="button"
            onClick={() => onLoadProfile("high_risk")}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-rose-50 text-rose-700 border border-rose-200 hover:bg-rose-100 transition-colors cursor-pointer"
          >
            <UserX className="h-3.5 w-3.5" />
            Load High-Risk Student
          </button>
          <button
            type="button"
            onClick={() => onLoadProfile("strong_performer")}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-emerald-50 text-emerald-700 border border-emerald-200 hover:bg-emerald-100 transition-colors cursor-pointer"
          >
            <UserCheck className="h-3.5 w-3.5" />
            Load Strong Student
          </button>
        </div>
      </div>

      {/* Form fields */}
      <div className="p-5 space-y-5">
        {/* Conditional G1 & G2 section for Mid-Semester mode */}
        {mode === "midterm" && gradeFields.length > 0 && (
          <div className="rounded-xl bg-teal-50/70 border border-teal-200 p-4 space-y-4">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-teal-800">
                Prior Term Grades (Mid-Semester Tracking)
              </span>
              <span className="text-xs text-teal-700">Scale: 0–20</span>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              {gradeFields.map((feat) => (
                <FieldControl
                  key={feat}
                  fdef={metadata.features[feat]}
                  value={formValues[feat]}
                  onChange={onFieldChange}
                />
              ))}
            </div>
          </div>
        )}

        {/* Core upfront fields */}
        <div className="space-y-4">
          <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Key Academic &amp; Study Factors
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            {nonGradeCore.map((feat) => (
              <div
                key={feat}
                className={feat === "absences" ? "sm:col-span-2" : ""}
              >
                <FieldControl
                  fdef={metadata.features[feat]}
                  value={formValues[feat]}
                  onChange={onFieldChange}
                />
              </div>
            ))}
          </div>
        </div>

        {/* Collapsible optional background factors */}
        <div className="border border-slate-200 rounded-xl overflow-hidden">
          <button
            type="button"
            onClick={() => setShowOptional((prev) => !prev)}
            className="w-full flex items-center justify-between px-4 py-3 bg-slate-50 hover:bg-slate-100 transition-colors text-left cursor-pointer"
          >
            <div>
              <span className="text-sm font-medium text-slate-800">
                Additional Background Factors (Optional)
              </span>
              <span className="block text-xs text-slate-500">
                {optionalFeatures.length} additional UCI features pre-filled with training medians/modes
              </span>
            </div>
            {showOptional ? (
              <ChevronUp className="h-4 w-4 text-slate-500 shrink-0" />
            ) : (
              <ChevronDown className="h-4 w-4 text-slate-500 shrink-0" />
            )}
          </button>

          {showOptional && (
            <div className="p-4 grid grid-cols-1 sm:grid-cols-2 gap-4 border-t border-slate-200 bg-white">
              {optionalFeatures.map((feat) => (
                <FieldControl
                  key={feat}
                  fdef={metadata.features[feat]}
                  value={formValues[feat]}
                  onChange={onFieldChange}
                />
              ))}
            </div>
          )}
        </div>

        {error && (
          <div
            role="alert"
            className="flex items-start gap-2.5 p-3 rounded-lg bg-rose-50 border border-rose-200 text-rose-800 text-sm"
          >
            <AlertCircle className="h-4 w-4 mt-0.5 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        <button
          type="submit"
          disabled={isPredicting}
          className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 hover:bg-indigo-700 disabled:bg-indigo-400 text-white font-medium text-sm py-3 px-4 shadow-sm transition-colors cursor-pointer disabled:cursor-not-allowed"
        >
          {isPredicting ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" />
              Analyzing Student Risk...
            </>
          ) : (
            <>
              <Sparkles className="h-4 w-4" />
              Predict Student Risk
            </>
          )}
        </button>
      </div>
    </form>
  );
}
