import { useCallback, useEffect, useState } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Activity, Award, BarChart3, Clock, RefreshCw, Sparkles, Trash2 } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api } from "@/lib/api";
import { formatConfidence, formatTimestamp } from "@/lib/utils";
import type { AnalyticsResponse } from "@/types/signai";

const SIGN_BAR_COLORS = [
  "#22D3EE",
  "#8B5CF6",
  "#38BDF8",
  "#A78BFA",
  "#6366F1",
  "#0EA5E9",
  "#7C3AED",
  "#06B6D4",
];

const CONFIDENCE_BIN_COLORS = [
  "#475569",
  "#64748B",
  "#6366F1",
  "#8B5CF6",
  "#38BDF8",
  "#22D3EE",
];

export function AnalyticsPage() {
  const [data, setData] = useState<AnalyticsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [clearing, setClearing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadAnalytics = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getAnalytics();
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load analytics.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAnalytics();
  }, [loadAnalytics]);

  const handleClear = async () => {
    setClearing(true);
    try {
      await api.clearAnalytics();
      await loadAnalytics();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to clear analytics.");
    } finally {
      setClearing(false);
    }
  };

  const runtime = data?.runtime_analytics;
  const evalData = data?.model_evaluation;
  const testMetrics = evalData?.test_metrics;
  const arch = data?.model_architecture;

  const formatMetric = (val: number | null | undefined) =>
    val !== null && val !== undefined ? formatConfidence(val) : "Not available";

  return (
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8 space-y-8">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <Badge variant="default" className="mb-2">
            Telemetry &amp; Evaluation
          </Badge>
          <h1 className="font-display text-2xl font-bold tracking-tight text-[#F8FAFC] sm:text-3xl">
            Analytics Dashboard
          </h1>
          <p className="mt-1.5 text-sm text-[#94A3B8]">
            Live prediction activity from actual model runs paired with authentic recorded checkpoint evaluation metrics.
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <Button variant="secondary" size="sm" onClick={loadAnalytics} disabled={loading}>
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={handleClear}
            disabled={clearing || !runtime?.total_predictions}
          >
            <Trash2 className="h-3.5 w-3.5" />
            Clear Runtime Logs
          </Button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-200">
          {error}
        </div>
      )}

      <Tabs defaultValue="runtime">
        <TabsList>
          <TabsTrigger value="runtime">Runtime Inference Analytics</TabsTrigger>
          <TabsTrigger value="evaluation">Model Evaluation & Training History</TabsTrigger>
        </TabsList>

        {/* Tab 1: Runtime Inference Analytics */}
        <TabsContent value="runtime" className="space-y-6">
          {loading && !data ? (
            <div className="space-y-6">
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                {Array.from({ length: 4 }).map((_, i) => (
                  <Skeleton key={i} className="h-32 w-full rounded-2xl" />
                ))}
              </div>
              <div className="grid gap-6 lg:grid-cols-12">
                <Skeleton className="h-[340px] lg:col-span-6 rounded-2xl" />
                <Skeleton className="h-[340px] lg:col-span-6 rounded-2xl" />
              </div>
            </div>
          ) : (
            <>
              {/* KPI Summary Row */}
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                <KpiCard
                  title="Total Predictions"
                  value={runtime ? String(runtime.total_predictions) : "0"}
                  sub={`Live: ${runtime?.by_source?.live_webcam ?? 0} · Upload: ${runtime?.by_source?.video_upload ?? 0}`}
                  icon={Activity}
                  accent="cyan"
                />
                <KpiCard
                  title="Average Confidence"
                  value={
                    runtime?.average_confidence !== null && runtime?.average_confidence !== undefined
                      ? formatConfidence(runtime.average_confidence)
                      : "Not available"
                  }
                  sub="Across accepted predictions"
                  icon={Sparkles}
                  accent="violet"
                />
                <KpiCard
                  title="Unique Signs Recognized"
                  value={runtime ? `${runtime.unique_signs_recognized} / 50` : "0 / 50"}
                  sub="Distinct Top-50 glosses"
                  icon={BarChart3}
                  accent="cyan"
                />
                <KpiCard
                  title="Avg Inference Latency"
                  value={
                    runtime?.average_latency_ms !== null && runtime?.average_latency_ms !== undefined
                      ? `${runtime.average_latency_ms} ms`
                      : "Not available"
                  }
                  sub={`PyTorch device: ${arch?.device ?? "—"}`}
                  icon={Clock}
                  accent="violet"
                />
              </div>

              {runtime && runtime.total_predictions === 0 ? (
                <Card className="p-10 text-center">
                  <p className="font-grotesk text-base font-semibold text-[#F8FAFC]">
                    No Runtime Predictions Recorded Yet
                  </p>
                  <p className="mt-2 text-sm text-[#94A3B8]">
                    SignAI never populates analytics with fake data. Start a Live Recognition session or
                    analyze a video on the Video Upload page to inspect real inference telemetry here.
                  </p>
                </Card>
              ) : (
            <>
              <div className="grid gap-6 lg:grid-cols-12">
                {/* Most Frequently Recognized Signs */}
                <Card className="lg:col-span-6">
                  <CardHeader>
                    <CardTitle className="text-base">Most Frequently Recognized Signs</CardTitle>
                    <CardDescription>Top predicted glosses by occurrence count</CardDescription>
                  </CardHeader>
                  <CardContent className="h-[280px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={runtime?.top_signs ?? []} margin={{ top: 8, right: 12, left: -12, bottom: 20 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                        <XAxis
                          dataKey="gloss"
                          stroke="#94a3b8"
                          fontSize={11}
                          angle={-25}
                          textAnchor="end"
                          interval={0}
                        />
                        <YAxis stroke="#94a3b8" fontSize={11} allowDecimals={false} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: "#0f172a",
                            border: "1px solid rgba(148,163,184,0.2)",
                            borderRadius: "10px",
                            color: "#f1f5f9",
                          }}
                        />
                        <Bar dataKey="count" name="Detections" radius={[6, 6, 0, 0]}>
                          {(runtime?.top_signs ?? []).map((_, index) => (
                            <Cell
                              key={`top-sign-${index}`}
                              fill={SIGN_BAR_COLORS[index % SIGN_BAR_COLORS.length]}
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </CardContent>
                </Card>

                {/* Confidence Distribution */}
                <Card className="lg:col-span-6">
                  <CardHeader>
                    <CardTitle className="text-base">Confidence Distribution</CardTitle>
                    <CardDescription>Softmax probability histogram across recorded predictions</CardDescription>
                  </CardHeader>
                  <CardContent className="h-[280px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={runtime?.confidence_distribution ?? []}
                        margin={{ top: 8, right: 12, left: -12, bottom: 8 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                        <XAxis dataKey="range" stroke="#94a3b8" fontSize={11} />
                        <YAxis stroke="#94a3b8" fontSize={11} allowDecimals={false} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: "#0f172a",
                            border: "1px solid rgba(148,163,184,0.2)",
                            borderRadius: "10px",
                            color: "#f1f5f9",
                          }}
                        />
                        <Bar dataKey="count" name="Predictions" radius={[6, 6, 0, 0]}>
                          {(runtime?.confidence_distribution ?? []).map((_, index) => (
                            <Cell
                              key={`conf-bin-${index}`}
                              fill={CONFIDENCE_BIN_COLORS[index % CONFIDENCE_BIN_COLORS.length]}
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </CardContent>
                </Card>
              </div>

              {/* Recognition Activity Over Time */}
              <Card>
                <CardHeader>
                  <CardTitle className="text-base">Recognition Activity Over Time</CardTitle>
                  <CardDescription>Number of committed predictions bucketed by minute</CardDescription>
                </CardHeader>
                <CardContent className="h-[260px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={runtime?.activity_over_time ?? []} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
                      <defs>
                        <linearGradient id="activityFill" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%" stopColor="#22D3EE" stopOpacity={0.35} />
                          <stop offset="65%" stopColor="#8B5CF6" stopOpacity={0.14} />
                          <stop offset="95%" stopColor="#070B14" stopOpacity={0.0} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                      <XAxis dataKey="label" stroke="#94a3b8" fontSize={11} />
                      <YAxis stroke="#94a3b8" fontSize={11} allowDecimals={false} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#111B2E",
                          border: "1px solid rgba(148,163,184,0.2)",
                          borderRadius: "10px",
                          color: "#F8FAFC",
                        }}
                      />
                      <Area
                        type="monotone"
                        dataKey="predictions"
                        name="Predictions"
                        stroke="#22D3EE"
                        strokeWidth={2.5}
                        fill="url(#activityFill)"
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>

              {/* Recent Prediction History Table */}
              <Card>
                <CardHeader>
                  <CardTitle className="text-base">Recent Prediction History</CardTitle>
                  <CardDescription>Latest {runtime?.recent_predictions.length ?? 0} model outputs</CardDescription>
                </CardHeader>
                <CardContent>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead>
                        <tr className="border-b border-slate-800 text-slate-400">
                          <th className="pb-3 font-medium">Sign Gloss</th>
                          <th className="pb-3 font-medium">Confidence</th>
                          <th className="pb-3 font-medium">Source</th>
                          <th className="pb-3 font-medium">Hands</th>
                          <th className="pb-3 font-medium">Latency</th>
                          <th className="pb-3 font-medium">Time</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/60">
                        {(runtime?.recent_predictions ?? []).map((ev) => (
                          <tr key={ev.id} className="text-slate-300">
                            <td className="py-2.5 font-semibold text-[#F8FAFC]">{ev.gloss}</td>
                            <td className="py-2.5 font-mono text-[#22D3EE]">{formatConfidence(ev.confidence)}</td>
                            <td className="py-2.5">
                              <Badge variant={ev.source === "video_upload" ? "violet" : "default"}>
                                {ev.source === "video_upload"
                                  ? "Video Upload"
                                  : ev.source === "local_camera"
                                    ? "Local OpenCV"
                                    : "Live Webcam"}
                              </Badge>
                            </td>
                            <td className="py-2.5 font-mono">{ev.hands_detected}</td>
                            <td className="py-2.5 font-mono">
                              {ev.latency_ms !== null ? `${ev.latency_ms} ms` : "—"}
                            </td>
                            <td className="py-2.5 font-mono text-[#94A3B8]">
                              {formatTimestamp(ev.timestamp)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </CardContent>
              </Card>
            </>
          )}
            </>
          )}
        </TabsContent>

        {/* Tab 2: Authentic Recorded Model Evaluation */}
        <TabsContent value="evaluation" className="space-y-6">
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            <KpiCard
              title="Checkpoint Val Macro-F1"
              value={formatMetric(evalData?.checkpoint_val_macro_f1)}
              sub={`Checkpoint epoch: ${arch?.checkpoint_epoch ?? "Not available"}`}
              icon={Award}
              accent="cyan"
            />
            <KpiCard
              title="Test Accuracy (Top-50)"
              value={formatMetric(testMetrics?.test_accuracy)}
              sub={
                evalData?.source_notebook
                  ? `Recorded in ${evalData.source_notebook}`
                  : "Source not available"
              }
              icon={Activity}
              accent="violet"
            />
            <KpiCard
              title="Test Macro-F1"
              value={formatMetric(testMetrics?.macro_f1)}
              sub={`Weighted F1: ${formatMetric(testMetrics?.weighted_f1)}`}
              icon={BarChart3}
              accent="cyan"
            />
            <KpiCard
              title="Test Macro Precision"
              value={formatMetric(testMetrics?.macro_precision)}
              sub="Stratified 75-video test split"
              icon={Sparkles}
              accent="violet"
            />
            <KpiCard
              title="Test Macro Recall"
              value={formatMetric(testMetrics?.macro_recall)}
              sub="Stratified 75-video test split"
              icon={Sparkles}
              accent="cyan"
            />
            <KpiCard
              title="Best Epoch Train Acc"
              value={formatMetric(evalData?.best_epoch_metrics?.train_accuracy)}
              sub={`Best Epoch Val Acc: ${formatMetric(evalData?.best_epoch_metrics?.val_accuracy)}`}
              icon={Clock}
              accent="violet"
            />
          </div>

          {evalData?.training_history?.length ? (
            <div className="grid gap-6 lg:grid-cols-2">
              <Card>
                <CardHeader>
                  <CardTitle className="text-base">Training & Validation Loss</CardTitle>
                  <CardDescription>
                    Recorded across {evalData.training_history.length} epochs in {evalData.source_notebook}
                  </CardDescription>
                </CardHeader>
                <CardContent className="h-[280px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={evalData.training_history} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                      <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={11} />
                      <YAxis stroke="#94a3b8" fontSize={11} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#0f172a",
                          border: "1px solid rgba(148,163,184,0.2)",
                          borderRadius: "10px",
                          color: "#f1f5f9",
                        }}
                      />
                      <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#22D3EE" dot={false} strokeWidth={2.5} />
                      <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#8B5CF6" dot={false} strokeWidth={2.5} />
                    </LineChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>

              <Card>
                <CardHeader>
                  <CardTitle className="text-base">Validation Accuracy &amp; Macro-F1</CardTitle>
                  <CardDescription>
                    Peak Validation Macro-F1 at Epoch {arch?.checkpoint_epoch ?? 25}
                  </CardDescription>
                </CardHeader>
                <CardContent className="h-[280px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={evalData.training_history} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                      <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={11} />
                      <YAxis stroke="#94a3b8" fontSize={11} domain={[0, 1]} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#111B2E",
                          border: "1px solid rgba(148,163,184,0.2)",
                          borderRadius: "10px",
                          color: "#F8FAFC",
                        }}
                      />
                      <Line type="monotone" dataKey="train_accuracy" name="Train Acc" stroke="#38BDF8" dot={false} strokeWidth={2} />
                      <Line type="monotone" dataKey="val_accuracy" name="Val Acc" stroke="#22D3EE" dot={false} strokeWidth={2} />
                      <Line type="monotone" dataKey="val_macro_f1" name="Val Macro-F1" stroke="#8B5CF6" dot={false} strokeWidth={2} />
                    </LineChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>
            </div>
          ) : (
            <Card className="p-8 text-center text-sm text-[#94A3B8]">
              Detailed epoch-by-epoch evaluation logs are not available.
            </Card>
          )}
        </TabsContent>
      </Tabs>
    </div>
  );
}

const KPI_THEMES = {
  cyan: {
    card: "border-white/[0.08] hover:border-[#22D3EE]/35",
    bar: "from-[#22D3EE] to-transparent",
    iconBox: "border-[#22D3EE]/30 bg-[#070B14] text-[#22D3EE]",
    value: "text-[#22D3EE]",
  },
  violet: {
    card: "border-white/[0.08] hover:border-[#8B5CF6]/35",
    bar: "from-[#8B5CF6] to-transparent",
    iconBox: "border-[#8B5CF6]/30 bg-[#070B14] text-[#8B5CF6]",
    value: "text-[#F8FAFC]",
  },
} as const;

function KpiCard({
  title,
  value,
  sub,
  icon: Icon,
  accent = "cyan",
}: {
  title: string;
  value: string;
  sub: string;
  icon: React.ComponentType<{ className?: string }>;
  accent?: keyof typeof KPI_THEMES;
}) {
  const theme = KPI_THEMES[accent];
  return (
    <Card className={`overflow-hidden ${theme.card}`}>
      <div className={`h-[2px] w-full bg-gradient-to-r ${theme.bar}`} />
      <CardContent className="p-5">
        <div className="flex items-center justify-between">
          <p className="text-xs font-medium text-[#94A3B8]">{title}</p>
          <div className={`flex h-8 w-8 items-center justify-center rounded-xl border ${theme.iconBox}`}>
            <Icon className="h-4 w-4" />
          </div>
        </div>
        <p className={`mt-2.5 font-display text-2xl font-bold tabular-nums ${theme.value}`}>{value}</p>
        <p className="mt-1 text-xs text-[#94A3B8]">{sub}</p>
      </CardContent>
    </Card>
  );
}
