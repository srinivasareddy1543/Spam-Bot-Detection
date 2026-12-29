import { motion } from 'framer-motion';
import { Activity, AlertTriangle, BarChart2, Database, ShieldCheck, CheckCircle2, XCircle } from 'lucide-react';
import { useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { twMerge } from 'tailwind-merge';
import AnalyzeLiveProfileCard from '../components/AnalyzeLiveProfileCard';

// Mocked response simulating the explanation_cache.json from backend
const mockExplanationData = {
  user_id: "24858289",
  prediction: "social_spambot",
  confidence: "96.00%",
  risk_level: "Critical Bot Activity",
  model_contributions: {
    behavioral_catboost_pct: 29.5,
    semantic_bert_pct: 5.3,
    structural_gnn_pct: 65.2
  },
  ensemble_narrative: "Prediction driven 29.5% by behavioral anomalies, 5.3% by spam language, 65.2% by graph patterns.",
  top_factors: [
    { feature: "engagement_ratio", contribution: 1.25 },
    { feature: "account_age_days", contribution: -0.84 },
    { feature: "follower_following_ratio", contribution: 0.65 },
    { feature: "tweets_per_day", contribution: 0.42 }
  ],
  behavioral_summary: "This account was classified as a social spambot because of:\n- anomalous favoriting velocity\n- suspicious account age\n- highly skewed follower/following imbalance"
};

const API = 'http://localhost:8000';

export default function InvestigationPage() {
  const [searchParams] = useSearchParams();
  const usernameParam = searchParams.get('username') || '';
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  
  // Report preview states
  const [previewData, setPreviewData] = useState<any>(null);
  const [previewLoading, setPreviewLoading] = useState<boolean>(false);
  const [isPreviewOpen, setIsPreviewOpen] = useState<boolean>(false);
  
  const isTwitter = data ? (data.profile?.platform || '').toLowerCase() === 'twitter' : false;

  const sourceBadgeClass = (source?: string) => {
    switch ((source || '').toLowerCase()) {
      case 'twitter_apify':
      case 'twitterapi_io':
      case 'twitter': return 'bg-blue-500/15 text-blue-300 border-blue-500/40';
      case 'instagram_apify':
      case 'instagram': return 'bg-pink-500/15 text-pink-200 border-pink-500/40';
      case 'apify': return 'bg-pink-500/15 text-pink-200 border-pink-500/40';
      case 'scraper': return 'bg-purple-500/15 text-purple-300 border-purple-500/40';
      case 'live_cache':
      case 'instagram_cache':
      case 'twitter_cache':
      case 'cache': return 'bg-yellow-500/15 text-yellow-200 border-yellow-500/40';
      case 'demo':
      case 'demo_fallback': return 'bg-slate-500/15 text-slate-300 border-slate-500/40';
      default: return 'bg-slate-700 text-slate-300 border-slate-600';
    }
  };

  // Report handlers
  const handlePreviewReport = async () => {
    if (!data?.investigation_id) return;
    setPreviewLoading(true);
    try {
      const res = await fetch(`${API}/api/reports/view/${data.investigation_id}`);
      if (!res.ok) throw new Error("Failed to load preview");
      const json = await res.json();
      setPreviewData(json);
      setIsPreviewOpen(true);
    } catch (err: any) {
      alert(err.message || "Could not load report preview");
    } finally {
      setPreviewLoading(false);
    }
  };

  const handleDownloadPDF = () => {
    if (!data?.investigation_id) return;
    window.open(`${API}/api/reports/pdf/${data.investigation_id}`, '_blank');
  };

  const handleDownloadCSV = () => {
    if (!data?.investigation_id) return;
    window.open(`${API}/api/reports/csv/${data.investigation_id}`, '_blank');
  };

  // Receives the full inference payload from AnalyzeLiveProfileCard
  const handleLiveResult = (inferenceResult: any) => {
    if (!inferenceResult?.success) {
      const userErr = inferenceResult?.detail || inferenceResult?.reason || inferenceResult?.error || "Analysis failed.";
      const errCode = inferenceResult?.error_code;
      const codeHints: Record<string, string> = {
        CONFIGURATION_ERROR: " (Backend configuration error — verify API keys in backend/.env then restart server)",
        RATE_LIMITED: " (Data provider rate limit hit — try again later)",
        PRIVATE_PROFILE: " (Private profiles have no public data to analyze)",
        PROFILE_NOT_FOUND: " (Username/URL does not match a known public profile)",
        INSTAGRAM_API_ERROR: " (Instagram data provider encountered an error)",
      };
      setError(`${userErr}${errCode && codeHints[errCode] ? codeHints[errCode] : ''}`);
      setData(null);
      return;
    }
    // Map the live inference response to the shape expected by the display components
    setError(null);
    setData({
      investigation_id: inferenceResult.id,
      user_id: inferenceResult.username,
      prediction: inferenceResult.prediction,
      display_label: inferenceResult.display_label,
      review_required: inferenceResult.review_required,
      confidence: `${(((inferenceResult.display_confidence ?? inferenceResult.confidence) || 0) * 100).toFixed(1)}%`,
      raw_confidence: inferenceResult.raw_confidence ?? inferenceResult.confidence,
      display_confidence: inferenceResult.display_confidence ?? inferenceResult.confidence,
      risk_level: inferenceResult.risk_level,
      model_contributions: inferenceResult.model_contributions,
      ensemble_narrative: inferenceResult.ensemble_narrative,
      top_factors: inferenceResult.top_factors || [],
      behavioral_summary: inferenceResult.behavioral_summary,
      // Additional live context shown in a new card
      profile: inferenceResult.profile,
      profile_source: inferenceResult.profile_source || inferenceResult.debug?.provider_used,
      posts_source: inferenceResult.posts_source || inferenceResult.debug?.posts_source,
      semantic_signals: inferenceResult.semantic_signals || [],
      graph_signals: inferenceResult.graph_signals || [],
      warnings: inferenceResult.warnings || [],
      debug: inferenceResult.debug || {},
      // PHASE D.7: Live Data Verification
      live_data_verification: inferenceResult.live_data_verification || null,
    });
  };

  const getRiskColor = (risk: string) => {
    if (risk.includes("Critical")) return "text-red-500 border-red-500/50 bg-red-500/10 shadow-[0_0_15px_rgba(239,68,68,0.2)]";
    if (risk.includes("High")) return "text-orange-500 border-orange-500/50 bg-orange-500/10";
    if (risk.includes("Medium")) return "text-yellow-500 border-yellow-500/50 bg-yellow-500/10";
    return "text-green-500 border-green-500/50 bg-green-500/10 shadow-[0_0_15px_rgba(34,197,94,0.2)]";
  };

  const getRiskIcon = (risk: string) => {
    if (risk.includes("Critical") || risk.includes("High")) return <AlertTriangle className="w-8 h-8" />;
    return <ShieldCheck className="w-8 h-8" />;
  };

  const handlePrint = () => {
    window.print();
  };

  return (
    <div className="p-8 max-w-6xl mx-auto space-y-8">
      <header className="flex justify-between items-start">
        <div>
          <h2 className="text-3xl font-bold text-white tracking-tight">AI Forensic Investigation</h2>
          <p className="text-slate-400 mt-2">Deep dive XAI analysis on individual social-media accounts (Twitter/X and Instagram).</p>
        </div>
        {data && (
          <div className="flex gap-2 print:hidden flex-wrap">
            <button 
              onClick={handlePreviewReport}
              disabled={previewLoading}
              className="px-3 py-1.5 bg-indigo-600 hover:bg-indigo-500 text-white font-medium rounded-lg text-sm transition-all duration-200 flex items-center gap-1.5 shadow-lg shadow-indigo-600/20 active:scale-95"
            >
              {previewLoading ? "Loading..." : "Preview Report"}
            </button>
            <button 
              onClick={handleDownloadPDF}
              className="px-3 py-1.5 bg-blue-600 hover:bg-blue-500 text-white font-medium rounded-lg text-sm transition-all duration-200 shadow-lg shadow-blue-600/20 active:scale-95"
            >
              Download PDF
            </button>
            <button 
              onClick={handleDownloadCSV}
              className="px-3 py-1.5 bg-emerald-600 hover:bg-emerald-500 text-white font-medium rounded-lg text-sm transition-all duration-200 shadow-lg shadow-emerald-600/20 active:scale-95"
            >
              Download CSV
            </button>
            <button 
              onClick={handlePrint}
              className="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-600 rounded-lg text-sm transition-colors"
            >
              Print Page
            </button>
          </div>
        )}
      </header>

      {/* Phase D: Real-time Live Profile Analysis Input */}
      <div className="print:hidden mb-8">
        <AnalyzeLiveProfileCard onAnalyze={handleLiveResult} initialValue={usernameParam} />
      </div>

      {error && (
        <div className="p-4 bg-red-500/20 border border-red-500/50 rounded-lg text-red-200">
          {error}
        </div>
      )}

      {/* Results Layout */}
      {data && (
        <motion.div 
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          className="grid grid-cols-1 lg:grid-cols-3 gap-6"
        >
          {/* Left Column: Summary & Risk */}
          <div className="space-y-6 lg:col-span-1">
            <div className={twMerge("glass-card p-6 border-2 flex flex-col items-center text-center", getRiskColor(data.risk_level))}>
              {getRiskIcon(data.risk_level)}
              <h3 className="text-xl font-bold mt-4">
                {data.review_required ? "LOW CONFIDENCE / NEEDS REVIEW" : data.risk_level}
              </h3>
              <p className="text-sm opacity-80 mt-1">Classification: {data.prediction.replace(/_/g, ' ').toUpperCase()}</p>
              <div className="mt-2 flex items-center gap-2">
                <span className="text-xs uppercase tracking-wider opacity-70">Platform</span>
                <span className={twMerge('px-2 py-0.5 rounded border text-xs', sourceBadgeClass(data.profile?.platform))}>
                  {(data.profile?.platform || 'unknown').toLowerCase() === 'twitter' ? 'Twitter/X' : (data.profile?.platform || 'Unknown').replace(/_/g, ' ')}
                </span>
              </div>
              <div className="mt-4 px-4 py-2 bg-slate-950/50 rounded-lg w-full">
                <span className="text-xs uppercase tracking-wider opacity-70">Ensemble Confidence</span>
                <p className="text-2xl font-bold font-mono">{data.confidence}</p>
                {typeof data.raw_confidence === 'number' && typeof data.display_confidence === 'number' && data.raw_confidence !== data.display_confidence && (
                  <p className="text-xs text-slate-500 mt-1">Raw confidence reduced for fallback posts source.</p>
                )}
              </div>
              <div className="mt-4 space-y-2 w-full">
                <div className="flex items-center justify-between gap-2 text-xs text-slate-300">
                  <span>Profile Source</span>
                  <span className={twMerge('px-2 py-0.5 rounded border', sourceBadgeClass(data.profile_source || data.debug?.provider_used))}>
                    {(data.profile_source || data.debug?.provider_used || 'unknown').replace(/_/g, ' ').toUpperCase()}
                  </span>
                </div>
                <div className="flex items-center justify-between gap-2 text-xs text-slate-300">
                  <span>Posts Source</span>
                  <span className={twMerge('px-2 py-0.5 rounded border', sourceBadgeClass(data.posts_source || data.debug?.posts_source))}>
                    {(data.posts_source || data.debug?.posts_source || 'unknown').replace(/_/g, ' ').toUpperCase()}
                  </span>
                </div>
              </div>
              {data.debug?.latency_ms && (
                <div className="flex items-center gap-1 mt-3 text-xs text-slate-400">
                  <Database className="w-3 h-3" />
                  <span>{data.debug.latency_ms}ms</span>
                </div>
              )}
            </div>

            {data.warnings && data.warnings.length > 0 && (
              <div className="glass-panel p-4 border border-yellow-500/30 bg-yellow-500/10 text-yellow-100 text-sm space-y-1">
                {data.warnings.map((warn: string, idx: number) => (
                  <div key={idx} className="flex items-start gap-1">
                    <span className="flex-shrink-0">⚠️</span>
                    <span>{warn}</span>
                  </div>
                ))}
              </div>
            )}

            {/* PHASE D.7: Live Data Verification Panel */}
            {data.live_data_verification && (
              <div className="glass-panel p-6 space-y-4">
                <h4 className="font-semibold text-white flex items-center gap-2">
                  <Database className="w-4 h-4 text-cyan-400" /> Live Data Verification
                </h4>
                <div className="space-y-3">
                  <div className="flex items-center justify-between p-3 bg-slate-800/50 rounded-lg border border-slate-700">
                    <span className="text-xs text-slate-400">Data Source</span>
                    <div className="flex items-center gap-2">
                      {data.live_data_verification.is_live_data ? (
                        <CheckCircle2 className="w-4 h-4 text-green-400" />
                      ) : (
                        <XCircle className="w-4 h-4 text-red-400" />
                      )}
                      <span className={twMerge('text-xs font-mono px-2 py-0.5 rounded', 
                        data.live_data_verification.is_live_data ? 'bg-green-500/20 text-green-300' : 'bg-red-500/20 text-red-300')}>
                        {data.live_data_verification.is_live_data ? 'LIVE DATA' : 'DEMO/FALLBACK'}
                      </span>
                    </div>
                  </div>
                  
                  <div className="grid grid-cols-2 gap-3">
                    <div className="p-3 bg-slate-800/50 rounded-lg border border-slate-700">
                      <span className="text-xs text-slate-400 block mb-1">Followers</span>
                      <span className="text-lg font-mono text-white">{data.live_data_verification.follower_count?.toLocaleString() || 0}</span>
                    </div>
                    <div className="p-3 bg-slate-800/50 rounded-lg border border-slate-700">
                      <span className="text-xs text-slate-400 block mb-1">Following</span>
                      <span className="text-lg font-mono text-white">{data.live_data_verification.following_count?.toLocaleString() || 0}</span>
                    </div>
                    <div className="p-3 bg-slate-800/50 rounded-lg border border-slate-700">
                      <span className="text-xs text-slate-400 block mb-1">
                        {isTwitter ? 'Tweets Count' : 'Posts Count'}
                      </span>
                      <span className="text-lg font-mono text-white">{data.live_data_verification.post_count?.toLocaleString() || 0}</span>
                    </div>
                    <div className="p-3 bg-slate-800/50 rounded-lg border border-slate-700">
                      <span className="text-xs text-slate-400 block mb-1">
                        {isTwitter ? 'Fetched Tweets' : 'Fetched Posts'}
                      </span>
                      <span className="text-lg font-mono text-white">{data.live_data_verification.fetched_posts_count || 0}</span>
                    </div>
                    <div className="p-3 bg-slate-800/50 rounded-lg border border-slate-700 col-span-2 flex items-center justify-between">
                      <span className="text-xs text-slate-400">Verified</span>
                      <span className={twMerge('text-xs font-semibold font-mono px-2 py-0.5 rounded border', 
                        data.live_data_verification.verified ? 'bg-blue-500/20 text-blue-300 border-blue-500/30' : 'bg-slate-700/50 text-slate-400 border-slate-600/30')}>
                        {data.live_data_verification.verified ? 'YES' : 'NO'}
                      </span>
                    </div>
                  </div>

                  <div className="p-3 bg-slate-800/50 rounded-lg border border-slate-700">
                    <span className="text-xs text-slate-400 block mb-1">Bio</span>
                    <p className="text-sm text-slate-300 line-clamp-2">{data.live_data_verification.bio || 'No bio available'}</p>
                  </div>

                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="text-slate-400">Profile Source:</span>
                    <span className={twMerge('px-2 py-0.5 rounded border', sourceBadgeClass(data.live_data_verification.profile_source))}>
                      {(data.live_data_verification.profile_source || 'unknown').replace(/_/g, ' ').toUpperCase()}
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="text-slate-400">Posts Source:</span>
                    <span className={twMerge('px-2 py-0.5 rounded border', sourceBadgeClass(data.live_data_verification.posts_source))}>
                      {(data.live_data_verification.posts_source || 'unknown').replace(/_/g, ' ').toUpperCase()}
                    </span>
                  </div>
                </div>
              </div>
            )}

            <div className="glass-panel p-6 space-y-4">
              <h4 className="font-semibold text-white flex items-center gap-2">
                <Activity className="w-4 h-4 text-blue-400" /> Ensemble Breakdown
              </h4>
              <p className="text-sm text-slate-300 italic">"{data.ensemble_narrative}"</p>
              <div className="space-y-3 pt-2">
                {Object.entries(data.model_contributions)
                  .filter(([key]) => !key.startsWith('_'))
                  .map(([key, val]: [string, any]) => (
                    <div key={key}>
                      <div className="flex justify-between text-xs mb-1">
                        <span className="text-slate-400 capitalize">{key.replace('_pct', '').replace('_', ' ')}</span>
                        <span className="text-white font-mono">{String(val)}%</span>
                      </div>
                      <div className="h-2 bg-slate-800 rounded-full overflow-hidden">
                        <motion.div 
                          initial={{ width: 0 }}
                          animate={{ width: `${val}%` }}
                          transition={{ duration: 1, ease: "easeOut" }}
                          className={twMerge("h-full", 
                            key.includes('catboost') ? 'bg-blue-500' : 
                            key.includes('bert') ? 'bg-purple-500' : 'bg-green-500'
                          )}
                        />
                      </div>
                    </div>
                  ))}
              </div>
            </div>
          </div>

          {/* Right Column: SHAP & Behaviors */}
          <div className="space-y-6 lg:col-span-2">
            <div className="glass-panel p-6">
              <h4 className="font-semibold text-white flex items-center gap-2 mb-4">
                <BarChart2 className="w-4 h-4 text-purple-400" /> Behavioral Threat Summary
              </h4>
              <div className="p-4 bg-slate-800/40 rounded-lg border border-slate-700/50 text-slate-300 whitespace-pre-line leading-relaxed">
                {data.behavioral_summary}
              </div>
            </div>

            <div className="glass-panel p-6">
              <h4 className="font-semibold text-white mb-6">SHAP Feature Influence</h4>
              <div className="space-y-4">
                {data.top_factors.map((factor: any, idx: number) => {
                  const isPositive = factor.contribution > 0;
                  return (
                    <motion.div 
                      key={factor.feature}
                      initial={{ opacity: 0, x: -20 }}
                      animate={{ opacity: 1, x: 0 }}
                      transition={{ delay: idx * 0.1 }}
                      className="flex items-center gap-4"
                    >
                      <div className="w-48 text-sm text-slate-400 text-right truncate">
                        {factor.feature.replace(/_/g, ' ')}
                      </div>
                      <div className="flex-1 flex items-center gap-2">
                        {/* Zero axis */}
                        <div className="w-1/2 flex justify-end pr-2 border-r border-slate-600">
                          {!isPositive && (
                            <motion.div 
                              initial={{ width: 0 }}
                              animate={{ width: `${Math.min(Math.abs(factor.contribution) * 50, 100)}%` }}
                              className="h-6 bg-blue-500/80 rounded-l-sm flex items-center justify-start px-2 text-xs font-mono"
                            >
                              {factor.contribution.toFixed(2)}
                            </motion.div>
                          )}
                        </div>
                        <div className="w-1/2 flex justify-start pl-2">
                          {isPositive && (
                            <motion.div 
                              initial={{ width: 0 }}
                              animate={{ width: `${Math.min(Math.abs(factor.contribution) * 50, 100)}%` }}
                              className="h-6 bg-red-500/80 rounded-r-sm flex items-center justify-end px-2 text-xs font-mono"
                            >
                              +{factor.contribution.toFixed(2)}
                            </motion.div>
                          )}
                        </div>
                      </div>
                    </motion.div>
                  );
                })}
                <div className="flex justify-between text-xs text-slate-500 mt-4 px-12">
                  <span>Pushes towards Genuine User</span>
                  <span>Pushes towards Bot</span>
                </div>
              </div>
            </div>
          </div>
        </motion.div>
      )}

      {isPreviewOpen && previewData && (
        <div className="fixed inset-0 bg-black/85 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <motion.div 
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            className="bg-slate-900 border border-slate-700 rounded-xl max-w-2xl w-full max-h-[85vh] overflow-y-auto p-6 space-y-6 shadow-2xl relative text-slate-100"
          >
            <button 
              onClick={() => setIsPreviewOpen(false)}
              className="absolute top-4 right-4 text-slate-400 hover:text-white text-lg font-mono focus:outline-none"
            >
              ✕
            </button>

            <div className="border-b border-slate-800 pb-4">
              <h3 className="text-xl font-bold text-white flex items-center gap-2">
                <span>Forensic Report Preview</span>
                <span className="text-xs font-mono font-normal text-slate-500 bg-slate-800 px-2 py-0.5 rounded border border-slate-700">
                  {previewData.platform.toUpperCase()}
                </span>
              </h3>
              <p className="text-xs text-slate-500 mt-1 font-mono">Case ID: {previewData.investigation_id}</p>
            </div>

            <div className="space-y-5">
              {/* Executive Summary */}
              <div className="p-4 bg-slate-950/60 rounded-lg border border-slate-800 space-y-3">
                <h4 className="text-xs font-bold uppercase tracking-wider text-cyan-400">EXECUTIVE SUMMARY</h4>
                <div className="grid grid-cols-3 gap-y-2 gap-x-4 text-sm">
                  <span className="text-slate-500 font-medium">Account:</span>
                  <span className="col-span-2 text-white font-mono">{previewData.username}</span>
                  
                  <span className="text-slate-500 font-medium">Prediction:</span>
                  <span className="col-span-2 text-white font-semibold">{previewData.report_data?.display_label}</span>
                  
                  <span className="text-slate-500 font-medium">Confidence:</span>
                  <span className="col-span-2 text-white font-mono">
                    {typeof previewData.confidence === 'number' 
                      ? `${(previewData.confidence * 100).toFixed(1)}%` 
                      : previewData.confidence}
                  </span>
                  
                  <span className="text-slate-500 font-medium">Risk Level:</span>
                  <span className="col-span-2 text-white">{previewData.risk_level}</span>
                  
                  <span className="text-slate-500 font-medium">Recommendation:</span>
                  <span className="col-span-2 text-slate-300">
                    {previewData.prediction === 'genuine_user' 
                      ? 'No suspicious automated behavior detected.' 
                      : 'Analyst review required. Monitor posting trends and restrict account access.'}
                  </span>
                </div>
              </div>

              {/* Profile Details */}
              <div className="space-y-2">
                <h4 className="text-xs font-bold uppercase tracking-wider text-cyan-400">Profile Metrics</h4>
                <div className="grid grid-cols-2 gap-3 text-xs bg-slate-850 p-3 rounded-lg border border-slate-800">
                  <div className="flex justify-between py-1 border-b border-slate-800/40">
                    <span className="text-slate-500">Followers:</span>
                    <span className="text-slate-200 font-mono">{(previewData.report_data?.profile?.followers || 0).toLocaleString()}</span>
                  </div>
                  <div className="flex justify-between py-1 border-b border-slate-800/40">
                    <span className="text-slate-500">Following:</span>
                    <span className="text-slate-200 font-mono">{(previewData.report_data?.profile?.following || 0).toLocaleString()}</span>
                  </div>
                  <div className="flex justify-between py-1 border-b border-slate-800/40">
                    <span className="text-slate-500">Posts Count:</span>
                    <span className="text-slate-200 font-mono">{(previewData.report_data?.profile?.statuses || 0).toLocaleString()}</span>
                  </div>
                  <div className="flex justify-between py-1 border-b border-slate-800/40">
                    <span className="text-slate-500">Verified status:</span>
                    <span className="text-slate-200">{previewData.report_data?.profile?.verified ? "Verified" : "Unverified"}</span>
                  </div>
                </div>
              </div>

              {/* Narrative Summary */}
              <div className="space-y-2">
                <h4 className="text-xs font-bold uppercase tracking-wider text-cyan-400">Narrative Analysis</h4>
                <p className="text-xs text-slate-300 bg-slate-950/20 p-3 rounded-lg border border-slate-800/60 whitespace-pre-line leading-relaxed">
                  {previewData.report_data?.behavioral_summary}
                </p>
              </div>
            </div>

            <div className="flex justify-end gap-3 pt-4 border-t border-slate-800">
              <button 
                onClick={() => setIsPreviewOpen(false)}
                className="px-4 py-2 bg-slate-800 hover:bg-slate-700 text-slate-300 rounded-lg text-sm transition-colors"
              >
                Close Preview
              </button>
            </div>
          </motion.div>
        </div>
      )}
    </div>
  );
}
