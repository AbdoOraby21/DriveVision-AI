import { useEffect, useState } from "react";
import axios from "axios";
import {
  Video,
  Upload,
  Play,
  Download,
  Loader2,
  Clock,
  Gauge,
  Layers,
  AlertCircle,
} from "lucide-react";

const API_URL = "http://127.0.0.1:8000";

const MODELS = [
  { id: "exp01", name: "Exp01 - Baseline" },
  { id: "exp02", name: "Exp02 - Augmentation" },
  { id: "exp03", name: "Exp03 - Class Weighted Loss" },
];

export default function VideoSegmentation() {
  const [file, setFile] = useState(null);
  const [model, setModel] = useState("exp03");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [resultUrl, setResultUrl] = useState(null);
  const [metadata, setMetadata] = useState(null);

  const originalUrl = file ? URL.createObjectURL(file) : null;

  useEffect(() => {
    return () => {
      if (originalUrl) URL.revokeObjectURL(originalUrl);
    };
  }, [originalUrl]);

  useEffect(() => {
    return () => {
      if (resultUrl) URL.revokeObjectURL(resultUrl);
    };
  }, [resultUrl]);

  const handleFileChange = (event) => {
    const selected = event.target.files?.[0];

    if (!selected) return;

    if (!selected.type.startsWith("video/") &&
        !selected.name.toLowerCase().endsWith(".mp4")) {
      setError("Please select a valid video file.");
      return;
    }

    setFile(selected);
    setResultUrl(null);
    setMetadata(null);
    setError("");
  };

  const processVideo = async () => {
    if (!file) {
      setError("Please upload a video first.");
      return;
    }

    setLoading(true);
    setError("");

    try {
      const formData = new FormData();
      formData.append("file", file);
      formData.append("model_id", model);

      const response = await axios.post(
        `${API_URL}/api/predict-video`,
        formData,
        {
          responseType: "blob",
          timeout: 0,
        }
      );

      const videoBlob = new Blob([response.data], {
        type: "video/mp4",
      });

      setResultUrl(URL.createObjectURL(videoBlob));

      const headers = response.headers;

      let classStats = [];

      try {
        const encoded = headers["x-class-stats"];

        if (encoded) {
          const base64 = encoded
            .replace(/-/g, "+")
            .replace(/_/g, "/");

          const decoded = decodeURIComponent(
            Array.from(atob(base64))
              .map((char) =>
                "%" + char.charCodeAt(0).toString(16).padStart(2, "0")
              )
              .join("")
          );

          classStats = JSON.parse(decoded);
        }
      } catch {
        console.warn("Could not decode class statistics.");
      }

      setMetadata({
        model: headers["x-model-id"],
        frames: headers["x-frames-processed"],
        sourceFps: headers["x-source-fps"],
        inference: headers["x-average-inference-ms"],
        processingFps: headers["x-processing-fps"],
        processingTime: headers["x-processing-seconds"],
        width: headers["x-video-width"],
        height: headers["x-video-height"],
        classStats,
      });
    } catch (err) {
      const message =
        err.response?.data instanceof Blob
          ? await err.response.data.text()
          : err.message;

      setError(message || "Video processing failed.");
    } finally {
      setLoading(false);
    }
  };

  const downloadVideo = () => {
    if (!resultUrl) return;

    const link = document.createElement("a");
    link.href = resultUrl;
    link.download = "drivevision_segmented.mp4";
    link.click();
  };

  return (
    <div className="space-y-6 text-gray-100">
      <div>
        <div className="flex items-center gap-3">
          <div className="rounded-xl bg-blue-500/10 p-3 text-blue-400">
            <Video size={26} />
          </div>

          <div>
            <h1 className="text-2xl font-bold">Video Segmentation</h1>
            <p className="mt-1 text-sm text-gray-400">
              Analyze road scenes frame by frame using deep learning.
            </p>
          </div>
        </div>
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <div className="space-y-5 rounded-2xl border border-gray-800 bg-[#111827] p-5">
          <h2 className="font-semibold">Video Configuration</h2>

          <label className="block text-sm text-gray-400">
            Select Model
          </label>

          <select
            value={model}
            onChange={(e) => setModel(e.target.value)}
            disabled={loading}
            className="w-full rounded-xl border border-gray-700 bg-[#0b1120] p-3 text-sm outline-none focus:border-blue-500"
          >
            {MODELS.map((item) => (
              <option key={item.id} value={item.id}>
                {item.name}
              </option>
            ))}
          </select>

          <label className="flex min-h-40 cursor-pointer flex-col items-center justify-center gap-3 rounded-xl border-2 border-dashed border-gray-700 bg-[#0b1120] p-5 text-center transition hover:border-blue-500">
            <Upload className="text-blue-400" size={30} />

            <span className="font-medium">
              {file ? file.name : "Upload an MP4 video"}
            </span>

            <span className="text-xs text-gray-500">
              Select a video from your device
            </span>

            <input
              type="file"
              accept="video/mp4,video/*,.mp4"
              onChange={handleFileChange}
              className="hidden"
            />
          </label>

          {file && (
            <div className="rounded-lg bg-gray-800/60 p-3 text-xs text-gray-400">
              <p>File: {file.name}</p>
              <p className="mt-1">
                Size: {(file.size / (1024 * 1024)).toFixed(2)} MB
              </p>
            </div>
          )}

          <button
            onClick={processVideo}
            disabled={!file || loading}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-blue-600 p-3 font-semibold transition hover:bg-blue-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? (
              <>
                <Loader2 className="animate-spin" size={18} />
                Processing Video...
              </>
            ) : (
              <>
                <Play size={18} />
                Run Segmentation
              </>
            )}
          </button>

          {error && (
            <div className="flex gap-2 rounded-xl border border-red-500/20 bg-red-500/10 p-3 text-sm text-red-400">
              <AlertCircle size={18} className="shrink-0" />
              <span className="break-all">{error}</span>
            </div>
          )}
        </div>

        <div className="space-y-4 lg:col-span-2">
          <div className="rounded-2xl border border-gray-800 bg-[#111827] p-5">
            <h2 className="mb-4 font-semibold">Original Video</h2>

            {originalUrl ? (
              <video
                src={originalUrl}
                controls
                className="max-h-[350px] w-full rounded-xl bg-black"
              />
            ) : (
              <div className="flex h-56 flex-col items-center justify-center gap-3 rounded-xl bg-[#0b1120] text-gray-500">
                <Video size={40} />
                <p className="text-sm">Upload a video to preview it</p>
              </div>
            )}
          </div>

          <div className="rounded-2xl border border-gray-800 bg-[#111827] p-5">
            <div className="mb-4 flex items-center justify-between">
              <h2 className="font-semibold">Segmentation Result</h2>

              {resultUrl && (
                <button
                  onClick={downloadVideo}
                  className="flex items-center gap-2 rounded-lg bg-blue-600 px-3 py-2 text-xs font-semibold hover:bg-blue-500"
                >
                  <Download size={15} />
                  Download MP4
                </button>
              )}
            </div>

            {resultUrl ? (
              <video
                src={resultUrl}
                controls
                className="max-h-[350px] w-full rounded-xl bg-black"
              />
            ) : (
              <div className="flex h-56 flex-col items-center justify-center gap-3 rounded-xl bg-[#0b1120] text-gray-500">
                <Layers size={40} />
                <p className="text-sm">
                  Segmentation output will appear here
                </p>
              </div>
            )}
          </div>
        </div>
      </div>

      {metadata && (
        <div className="space-y-5">
          <h2 className="text-lg font-bold">Processing Statistics</h2>

          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {[
              {
                label: "Frames Processed",
                value: metadata.frames || "N/A",
                icon: Layers,
              },
              {
                label: "Average Inference",
                value: metadata.inference
                  ? `${Number(metadata.inference).toFixed(2)} ms`
                  : "N/A",
                icon: Clock,
              },
              {
                label: "Processing FPS",
                value: metadata.processingFps
                  ? Number(metadata.processingFps).toFixed(2)
                  : "N/A",
                icon: Gauge,
              },
              {
                label: "Processing Time",
                value: metadata.processingTime
                  ? `${Number(metadata.processingTime).toFixed(2)} s`
                  : "N/A",
                icon: Video,
              },
            ].map((stat) => {
              const Icon = stat.icon;

              return (
                <div
                  key={stat.label}
                  className="rounded-xl border border-gray-800 bg-[#111827] p-4"
                >
                  <div className="mb-3 flex items-center gap-2 text-gray-400">
                    <Icon size={18} />
                    <span className="text-xs">{stat.label}</span>
                  </div>

                  <p className="text-2xl font-bold">{stat.value}</p>
                </div>
              );
            })}
          </div>

          {metadata.classStats?.length > 0 && (
            <div className="rounded-2xl border border-gray-800 bg-[#111827] p-5">
              <h3 className="mb-4 font-semibold">
                Detected Classes Distribution
              </h3>

              <div className="space-y-4">
                {metadata.classStats.map((item, index) => {
                  const name =
                    item.class_name || item.name || `Class ${index}`;

                  const percentage = Number(
                    item.percentage ?? item.pixel_percentage ?? 0
                  );

                  return (
                    <div key={`${name}-${index}`}>
                      <div className="mb-1 flex justify-between text-sm">
                        <span className="text-gray-300">{name}</span>
                        <span className="text-gray-400">
                          {percentage.toFixed(2)}%
                        </span>
                      </div>

                      <div className="h-2 overflow-hidden rounded-full bg-gray-800">
                        <div
                          className="h-full rounded-full bg-blue-500"
                          style={{
                            width: `${Math.min(100, Math.max(0, percentage))}%`,
                          }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}