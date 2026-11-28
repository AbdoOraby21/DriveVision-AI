
import { useState } from "react";
import axios from "axios";
import {
  Upload,
  Image as ImageIcon,
  Loader2,
  Play,
  Clock3,
  Layers3,
  AlertCircle,
} from "lucide-react";

const API_URL = "http://127.0.0.1:8000";

const modelOptions = [
  { id: "exp01", name: "Experiment 01 - Baseline" },
  { id: "exp02", name: "Experiment 02 - Augmentation" },
  { id: "exp03", name: "Experiment 03 - Class Weighted Loss" },
];

export default function ImageSegmentation() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [modelId, setModelId] = useState("exp03");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  function handleFileChange(event) {
    const selectedFile = event.target.files?.[0];
    if (!selectedFile) return;

    if (!selectedFile.type.startsWith("image/")) {
      setError("Please select a valid image file.");
      return;
    }

    setFile(selectedFile);
    setPreview(URL.createObjectURL(selectedFile));
    setResult(null);
    setError("");
  }

  async function handlePredict() {
    if (!file) {
      setError("Please upload an image first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    const formData = new FormData();
    formData.append("file", file);
    formData.append("model_id", modelId);

    try {
      const response = await axios.post(
        `${API_URL}/api/predict`,
        formData
      );

      if (!response.data.success) {
        throw new Error("Prediction failed.");
      }

      setResult(response.data);
    } catch (err) {
      console.error(err);
      setError(
        err.response?.data?.detail ||
        "Could not connect to the API. Make sure the FastAPI server is running."
      );
    } finally {
      setLoading(false);
    }
  }

  function imageSource(value) {
    if (!value) return null;
    return value.startsWith("data:")
      ? value
      : `data:image/png;base64,${value}`;
  }

  return (
    <div className="space-y-7">
      <div>
        <p className="text-sm text-emerald-400">Computer Vision / Analysis</p>
        <h1 className="mt-2 text-3xl font-bold">Image Segmentation</h1>
        <p className="mt-2 text-sm text-slate-400">
          Upload a road scene and analyze it using your trained CamVid models.
        </p>
      </div>

      <div className="grid gap-5 xl:grid-cols-[1fr_320px]">
        <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="mb-5 flex items-center gap-2">
            <Upload size={19} className="text-emerald-400" />
            <h2 className="font-semibold">Upload Image</h2>
          </div>

          <label className="flex min-h-64 cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-700 bg-slate-950/50 p-6 text-center transition hover:border-emerald-500/60">
            {preview ? (
              <img
                src={preview}
                alt="Selected preview"
                className="max-h-72 max-w-full rounded-lg object-contain"
              />
            ) : (
              <>
                <div className="mb-4 rounded-2xl bg-slate-800 p-4 text-emerald-400">
                  <ImageIcon size={30} />
                </div>
                <p className="font-medium">Drop your image here</p>
                <p className="mt-2 text-xs text-slate-500">
                  or click to browse from your device
                </p>
                <p className="mt-4 text-xs text-slate-600">
                  PNG, JPG, JPEG
                </p>
              </>
            )}

            <input
              type="file"
              accept="image/png,image/jpeg,image/jpg"
              className="hidden"
              onChange={handleFileChange}
            />
          </label>

          {file && (
            <div className="mt-4 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
              <span className="break-all">{file.name}</span>
              <span>{(file.size / 1024 / 1024).toFixed(2)} MB</span>
            </div>
          )}
        </section>

        <section className="h-fit rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          <h2 className="font-semibold">Inference Settings</h2>
          <p className="mt-1 text-xs text-slate-500">
            Configure your segmentation model
          </p>

          <label className="mt-6 block text-xs font-medium text-slate-400">
            Select Model
          </label>

          <select
            value={modelId}
            onChange={(event) => setModelId(event.target.value)}
            className="mt-2 w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-3 text-sm text-white outline-none focus:border-emerald-500"
          >
            {modelOptions.map((model) => (
              <option key={model.id} value={model.id}>
                {model.name}
              </option>
            ))}
          </select>

          <div className="mt-5 rounded-xl border border-slate-800 bg-slate-950 p-3">
            <div className="flex items-center justify-between text-xs">
              <span className="text-slate-500">Input Resolution</span>
              <span className="font-medium text-slate-300">320 × 240</span>
            </div>
            <div className="mt-3 flex items-center justify-between text-xs">
              <span className="text-slate-500">Dataset</span>
              <span className="font-medium text-slate-300">CamVid</span>
            </div>
            <div className="mt-3 flex items-center justify-between text-xs">
              <span className="text-slate-500">Classes</span>
              <span className="font-medium text-slate-300">31</span>
            </div>
          </div>

          <button
            onClick={handlePredict}
            disabled={!file || loading}
            className="mt-6 flex w-full items-center justify-center gap-2 rounded-xl bg-emerald-500 px-4 py-3 text-sm font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-40"
          >
            {loading ? (
              <>
                <Loader2 size={18} className="animate-spin" />
                Processing...
              </>
            ) : (
              <>
                <Play size={17} />
                Run Segmentation
              </>
            )}
          </button>
        </section>
      </div>

      {error && (
        <div className="flex items-start gap-3 rounded-xl border border-red-500/20 bg-red-500/10 p-4 text-sm text-red-300">
          <AlertCircle size={19} className="shrink-0" />
          {error}
        </div>
      )}

      {result && (
        <section className="space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-xl font-bold">Segmentation Results</h2>
              <p className="mt-1 text-xs text-slate-500">
                Model: {modelId.toUpperCase()}
              </p>
            </div>
            <div className="flex items-center gap-2 rounded-xl border border-emerald-500/20 bg-emerald-500/10 px-4 py-2 text-sm text-emerald-400">
              <Clock3 size={16} />
              {(result.inference_ms ?? 0).toFixed(2)} ms
            </div>
          </div>

          <div className="grid gap-5 md:grid-cols-3">
            {[
            { title: "Original Image", value: result.images?.original },
            { title: "Segmentation Mask", value: result.images?.mask },
            { title: "Overlay Result", value: result.images?.overlay },
              ].map((item) => (
              <div
                key={item.title}
                className="overflow-hidden rounded-2xl border border-slate-800 bg-slate-900/70"
              >
                <div className="border-b border-slate-800 px-4 py-3 text-sm font-medium">
                  {item.title}
                </div>
                {item.value ? (
                  <img
                    src={imageSource(item.value)}
                    alt={item.title}
                    className="aspect-[4/3] w-full bg-slate-950 object-contain"
                  />
                ) : (
                  <div className="flex aspect-[4/3] items-center justify-center text-sm text-slate-500">
                    Image not returned by API
                  </div>
                )}
              </div>
            ))}
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
            <div className="mb-5 flex items-center gap-2">
              <Layers3 size={19} className="text-emerald-400" />
              <h3 className="font-semibold">Detected Classes</h3>
            </div>

            {result.class_stats?.length ? (
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {result.class_stats.map((item, index) => {
                  const name = item.class_name ?? item.name ?? `Class ${item.class_id ?? index}`;
                  const percentage = Number(item.percentage ?? item.percent ?? 0);

                  return (
                    <div
                      key={`${name}-${index}`}
                      className="rounded-xl border border-slate-800 bg-slate-950 p-3"
                    >
                      <div className="mb-2 flex items-center justify-between gap-2">
                        <span className="text-sm text-slate-300">{name}</span>
                        <span className="text-sm font-semibold text-emerald-400">
                          {percentage.toFixed(2)}%
                        </span>
                      </div>
                      <div className="h-1.5 overflow-hidden rounded-full bg-slate-800">
                        <div
                          className="h-full rounded-full bg-emerald-500"
                          style={{ width: `${Math.min(100, Math.max(0, percentage))}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            ) : (
              <p className="text-sm text-slate-500">
                No class statistics were returned.
              </p>
            )}
          </div>
        </section>
      )}
    </div>
  );
}
