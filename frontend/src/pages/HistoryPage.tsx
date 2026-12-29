import React, { useState, useEffect, useCallback } from 'react';
import { useNavigate } from 'react-router-dom';
import { motion, AnimatePresence } from 'framer-motion';
import { History, Search, Filter, RefreshCw, AlertTriangle, ShieldCheck, ChevronRight, Clock, Database, TrendingUp, FileText, FileSpreadsheet, Download, Eye } from 'lucide-react';

const API = 'http://localhost:8000';

const PREDICTION_COLORS: Record<string, string> = {
  genuine_user:        'text-green-400 bg-green-400/10 border-green-400/30',
  fake_follower:       'text-orange-400 bg-orange-400/10 border-orange-400/30',
  social_spambot:      'text-red-400 bg-red-400/10 border-red-400/30',
  traditional_spambot: 'text-rose-400 bg-rose-400/10 border-rose-400/30',
};

const RISK_ICONS: Record<string, React.ReactNode> = {
  genuine_user: <ShieldCheck className="w-4 h-4 text-green-400" />,
  default:      <AlertTriangle className="w-4 h-4 text-red-400" />,
};

const formatDate = (iso: string) => {
  if (!iso) return '—';
  try {
    return new Date(iso).toLocaleString('en-GB', { dateStyle: 'medium', timeStyle: 'short' });
  } catch { return iso; }
};

const ConfidencePill = ({ value }: { value: number }) => {
  const pct = Math.round(value * 100);
  const color = pct >= 90 ? 'bg-red-500' : pct >= 70 ? 'bg-orange-500' : 'bg-yellow-500';
  return (
    <div className="flex items-center gap-2 min-w-[90px]">
      <div className="flex-1 h-1.5 bg-slate-700 rounded-full overflow-hidden">
        <div className={`h-full ${color} rounded-full`} style={{ width: `${pct}%` }} />
      </div>
      <span className="text-xs font-mono text-white w-10 text-right">{pct}%</span>
    </div>
  );
};

export default function HistoryPage() {
  const navigate = useNavigate();
  const [activeTab, setActiveTab] = useState<'detections' | 'reports'>('detections');
  
  // Detections States
  const [items, setItems]         = useState<any[]>([]);
  const [stats, setStats]         = useState<any>(null);
  const [total, setTotal]         = useState(0);
  const [page, setPage]           = useState(1);
  const [loading, setLoading]     = useState(true);
  const [search, setSearch]       = useState('');
  const [filter, setFilter]       = useState('');
  const [sortDir, setSortDir]     = useState<'desc' | 'asc'>('desc');
  const [selected, setSelected]   = useState<any>(null);
  
  // Reports States
  const [reports, setReports]     = useState<any[]>([]);
  const [reportStats, setReportStats] = useState<any>(null);
  const [reportsLoading, setReportsLoading] = useState<boolean>(false);
  const [previewReportData, setPreviewReportData] = useState<any>(null);
  const [previewLoading, setPreviewLoading] = useState<boolean>(false);
  const [isPreviewOpen, setIsPreviewOpen] = useState<boolean>(false);
  
  const limit = 15;

  const fetchHistory = useCallback(async () => {
    setLoading(true);
    const params = new URLSearchParams({
      limit: String(limit),
      offset: String((page - 1) * limit),
      sort_dir: sortDir,
    });
    if (search) params.set('search', search);
    if (filter) params.set('prediction', filter);

    try {
      const [histRes, statsRes] = await Promise.all([
        fetch(`${API}/api/history/?${params}`).then(r => r.json()),
        fetch(`${API}/api/history/stats`).then(r => r.json()),
      ]);
      setItems(histRes.items || []);
      setTotal(histRes.total || 0);
      setStats(statsRes);
    } catch {
      setItems([]);
    } finally {
      setLoading(false);
    }
  }, [page, search, filter, sortDir]);

  const fetchReports = useCallback(async () => {
    setReportsLoading(true);
    try {
      const [listRes, statsRes] = await Promise.all([
        fetch(`${API}/api/reports`).then(r => r.json()),
        fetch(`${API}/api/reports/stats`).then(r => r.json()),
      ]);
      setReports(listRes || []);
      setReportStats(statsRes);
    } catch (e) {
      console.error("Failed to fetch reports list/stats", e);
    } finally {
      setReportsLoading(false);
    }
  }, []);

  const handlePreviewReport = async (investigationId: string) => {
    if (!investigationId) return;
    setPreviewLoading(true);
    try {
      const res = await fetch(`${API}/api/reports/view/${investigationId}`);
      if (!res.ok) throw new Error("Failed to load preview");
      const json = await res.json();
      setPreviewReportData(json);
      setIsPreviewOpen(true);
    } catch (err: any) {
      alert(err.message || "Could not load report preview");
    } finally {
      setPreviewLoading(false);
    }
  };

  useEffect(() => {
    if (activeTab === 'reports') {
      fetchReports();
    } else {
      fetchHistory();
    }
  }, [activeTab, fetchHistory, fetchReports]);

  useEffect(() => { setPage(1); }, [search, filter]);

  const totalPages = Math.ceil(total / limit);

  return (
    <div className="p-8 max-w-7xl mx-auto space-y-6">
      {/* Header */}
      <header className="flex justify-between items-start">
        <div>
          <h2 className="text-3xl font-bold text-white tracking-tight flex items-center gap-3">
            <History className="w-8 h-8 text-blue-400" />
            {activeTab === 'reports' ? 'Exported Reports Archive' : 'Detection History'}
          </h2>
          <p className="text-slate-400 mt-2">
            {activeTab === 'reports' ? 'Manage, download, and preview generated PDF and CSV forensic reports.' : 'All live forensic investigations stored in SQLite.'}
          </p>
        </div>
        <button 
          onClick={activeTab === 'reports' ? fetchReports : fetchHistory} 
          className="flex items-center gap-2 px-4 py-2 bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-600 rounded-lg transition-colors text-sm"
        >
          <RefreshCw className="w-4 h-4" /> Refresh
        </button>
      </header>

      {/* Tabs Selector */}
      <div className="flex border-b border-slate-800 gap-4">
        <button
          onClick={() => setActiveTab('detections')}
          className={`pb-2 px-2 text-sm font-semibold border-b-2 transition-all duration-200 ${
            activeTab === 'detections' ? 'border-blue-500 text-white font-bold' : 'border-transparent text-slate-400 hover:text-slate-200'
          }`}
        >
          Detection History
        </button>
        <button
          onClick={() => setActiveTab('reports')}
          className={`pb-2 px-2 text-sm font-semibold border-b-2 transition-all duration-200 ${
            activeTab === 'reports' ? 'border-blue-500 text-white font-bold' : 'border-transparent text-slate-400 hover:text-slate-200'
          }`}
        >
          Reports Archive
        </button>
      </div>

      {/* Detections Stats Cards */}
      {activeTab === 'detections' && stats && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          {[
            { label: 'Total Investigations', value: stats.total_investigations, icon: <Database className="w-5 h-5 text-blue-400" />, color: 'text-blue-400' },
            { label: 'Bots Detected', value: stats.bot_count, icon: <AlertTriangle className="w-5 h-5 text-red-400" />, color: 'text-red-400' },
            { label: 'Genuine Accounts', value: stats.genuine_count, icon: <ShieldCheck className="w-5 h-5 text-green-400" />, color: 'text-green-400' },
            { label: 'Detection Rate', value: stats.total_investigations > 0 ? `${Math.round((stats.bot_count / stats.total_investigations) * 100)}%` : '—', icon: <TrendingUp className="w-5 h-5 text-orange-400" />, color: 'text-orange-400' },
          ].map(card => (
            <motion.div key={card.label} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} className="glass-panel p-4">
              <div className="flex items-center justify-between mb-1">
                <span className="text-xs text-slate-400">{card.label}</span>
                {card.icon}
              </div>
              <p className={`text-2xl font-bold ${card.color}`}>{card.value}</p>
            </motion.div>
          ))}
        </div>
      )}

      {/* Reports Stats Cards */}
      {activeTab === 'reports' && reportStats && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          {[
            { label: 'Total Reports', value: reportStats.total_reports, icon: <Database className="w-5 h-5 text-blue-500" />, color: 'text-blue-400' },
            { label: 'PDF Reports', value: reportStats.pdf_reports, icon: <FileText className="w-5 h-5 text-rose-500" />, color: 'text-rose-500' },
            { label: 'CSV Reports', value: reportStats.csv_reports, icon: <FileSpreadsheet className="w-5 h-5 text-emerald-400" />, color: 'text-emerald-400' },
            { label: 'Generated Today', value: reportStats.reports_today, icon: <Clock className="w-5 h-5 text-amber-500" />, color: 'text-amber-500' },
          ].map(card => (
            <motion.div key={card.label} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} className="glass-panel p-4">
              <div className="flex items-center justify-between mb-1">
                <span className="text-xs text-slate-400">{card.label}</span>
                {card.icon}
              </div>
              <p className={`text-2xl font-bold ${card.color}`}>{card.value}</p>
            </motion.div>
          ))}
        </div>
      )}

      {/* Filters (Detections only) */}
      {activeTab === 'detections' && (
        <div className="flex flex-wrap gap-3">
          <div className="relative flex-1 min-w-[200px]">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-500" />
            <input
              type="text"
              placeholder="Search username..."
              value={search}
              onChange={e => setSearch(e.target.value)}
              className="w-full pl-9 pr-4 py-2 bg-slate-900 border border-slate-700 rounded-lg text-white text-sm placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
          </div>
          <div className="relative">
            <Filter className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-500" />
            <select
              value={filter}
              onChange={e => setFilter(e.target.value)}
              className="pl-9 pr-8 py-2 bg-slate-900 border border-slate-700 rounded-lg text-white text-sm focus:outline-none focus:ring-2 focus:ring-blue-500 appearance-none"
            >
              <option value="">All Types</option>
              <option value="genuine_user">Genuine User</option>
              <option value="fake_follower">Fake Follower</option>
              <option value="social_spambot">Social Spambot</option>
              <option value="traditional_spambot">Traditional Spambot</option>
            </select>
          </div>
          <button
            onClick={() => setSortDir(d => d === 'desc' ? 'asc' : 'desc')}
            className="flex items-center gap-2 px-3 py-2 bg-slate-900 border border-slate-700 rounded-lg text-slate-300 text-sm hover:bg-slate-800 transition-colors"
          >
            <Clock className="w-4 h-4" />
            {sortDir === 'desc' ? 'Newest First' : 'Oldest First'}
          </button>
        </div>
      )}

      {/* Table (Detections only) */}
      {activeTab === 'detections' && (
        <div className="glass-panel overflow-hidden">
          {loading ? (
            <div className="flex items-center justify-center py-16 gap-3 text-slate-400">
              <RefreshCw className="w-5 h-5 animate-spin" />
              Loading investigations...
            </div>
          ) : items.length === 0 ? (
            <div className="text-center py-16 text-slate-500">
              <History className="w-12 h-12 mx-auto mb-4 opacity-30" />
              <p className="text-lg">No investigations yet.</p>
              <p className="text-sm mt-1">Analyze a profile on the Investigation page to see results here.</p>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-slate-700 text-left">
                    <th className="px-4 py-3 text-xs font-semibold text-slate-400 uppercase tracking-wider">Account</th>
                    <th className="px-4 py-3 text-xs font-semibold text-slate-400 uppercase tracking-wider">Classification</th>
                    <th className="px-4 py-3 text-xs font-semibold text-slate-400 uppercase tracking-wider">Confidence</th>
                    <th className="px-4 py-3 text-xs font-semibold text-slate-400 uppercase tracking-wider">Source</th>
                    <th className="px-4 py-3 text-xs font-semibold text-slate-400 uppercase tracking-wider">Analyzed At</th>
                    <th className="px-4 py-3 text-xs font-semibold text-slate-400 uppercase tracking-wider"></th>
                  </tr>
                </thead>
                <tbody>
                  <AnimatePresence>
                    {items.map((item, idx) => (
                      <motion.tr
                        key={item.id}
                        initial={{ opacity: 0, x: -10 }}
                        animate={{ opacity: 1, x: 0 }}
                        transition={{ delay: idx * 0.03 }}
                        onClick={() => setSelected(selected?.id === item.id ? null : item)}
                        className="border-b border-slate-800 hover:bg-slate-800/50 cursor-pointer transition-colors"
                      >
                        <td className="px-4 py-3">
                          <span className="font-mono text-white">@{item.username}</span>
                          <span className="ml-2 text-xs text-slate-500">{item.platform}</span>
                        </td>
                        <td className="px-4 py-3">
                          <span className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded border text-xs font-medium ${PREDICTION_COLORS[item.prediction] || 'text-slate-300 border-slate-600'}`}>
                            {item.prediction === 'genuine_user' ? <ShieldCheck className="w-3 h-3" /> : <AlertTriangle className="w-3 h-3" />}
                            {item.prediction.replace(/_/g, ' ')}
                          </span>
                        </td>
                        <td className="px-4 py-3">
                          <ConfidencePill value={item.confidence} />
                        </td>
                        <td className="px-4 py-3">
                          <span className="text-xs text-slate-400 bg-slate-800 px-2 py-0.5 rounded">{item.provider_source || '—'}</span>
                        </td>
                        <td className="px-4 py-3 text-xs text-slate-400">{formatDate(item.created_at)}</td>
                        <td className="px-4 py-3">
                          <ChevronRight className={`w-4 h-4 text-slate-500 transition-transform ${selected?.id === item.id ? 'rotate-90' : ''}`} />
                        </td>
                      </motion.tr>
                    ))}
                  </AnimatePresence>
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {/* Table (Reports only) */}
      {activeTab === 'reports' && (
        <div className="glass-panel overflow-hidden">
          {reportsLoading ? (
            <div className="flex items-center justify-center py-16 gap-3 text-slate-400">
              <RefreshCw className="w-5 h-5 animate-spin" />
              Loading generated reports...
            </div>
          ) : reports.length === 0 ? (
            <div className="text-center py-16 text-slate-500">
              <FileText className="w-12 h-12 mx-auto mb-4 opacity-30" />
              <p className="text-lg">No reports generated yet.</p>
              <p className="text-sm mt-1">Export PDF or CSV reports from the Investigation page.</p>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-slate-700 text-left">
                    <th className="px-4 py-3 text-xs font-semibold text-slate-400 uppercase tracking-wider">Report Type</th>
                    <th className="px-4 py-3 text-xs font-semibold text-slate-400 uppercase tracking-wider">Platform</th>
                    <th className="px-4 py-3 text-xs font-semibold text-slate-400 uppercase tracking-wider">Username</th>
                    <th className="px-4 py-3 text-xs font-semibold text-slate-400 uppercase tracking-wider">Generated Time</th>
                    <th className="px-4 py-3 text-xs font-semibold text-slate-400 uppercase tracking-wider text-right">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  <AnimatePresence>
                    {reports.map((item, idx) => (
                      <motion.tr
                        key={item.id}
                        initial={{ opacity: 0, x: -10 }}
                        animate={{ opacity: 1, x: 0 }}
                        transition={{ delay: idx * 0.03 }}
                        className="border-b border-slate-800 hover:bg-slate-800/30 transition-colors"
                      >
                        <td className="px-4 py-3">
                          <span className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded border text-xs font-mono font-bold ${
                            item.report_type === 'pdf' ? 'text-rose-400 bg-rose-400/10 border-rose-500/30' : 'text-emerald-400 bg-emerald-400/10 border-emerald-500/30'
                          }`}>
                            {item.report_type === 'pdf' ? <FileText className="w-3.5 h-3.5" /> : <FileSpreadsheet className="w-3.5 h-3.5" />}
                            {item.report_type.toUpperCase()}
                          </span>
                        </td>
                        <td className="px-4 py-3">
                          <span className="text-xs uppercase font-semibold text-slate-300 bg-slate-800 px-2 py-0.5 rounded border border-slate-700">
                            {item.platform || 'TWITTER'}
                          </span>
                        </td>
                        <td className="px-4 py-3 font-mono text-white">
                          @{item.username}
                        </td>
                        <td className="px-4 py-3 text-xs text-slate-400">
                          {formatDate(item.created_at)}
                        </td>
                        <td className="px-4 py-3 text-right">
                          <div className="flex gap-2 justify-end">
                            <button
                              onClick={() => handlePreviewReport(item.investigation_id)}
                              className="px-2 py-1 bg-indigo-600 hover:bg-indigo-500 text-white rounded text-xs font-medium flex items-center gap-1 transition-all active:scale-95 shadow-md shadow-indigo-600/10"
                            >
                              <Eye className="w-3.5 h-3.5" /> Preview
                            </button>
                            <a
                              href={`${API}/api/reports/${item.report_type}/${item.investigation_id}`}
                              target="_blank"
                              rel="noreferrer"
                              className="px-2 py-1 bg-slate-800 hover:bg-slate-700 text-slate-200 rounded text-xs font-medium flex items-center gap-1 border border-slate-600 transition-all active:scale-95"
                            >
                              <Download className="w-3.5 h-3.5" /> Download
                            </a>
                          </div>
                        </td>
                      </motion.tr>
                    ))}
                  </AnimatePresence>
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {/* Expanded Detail Panel (Detections only) */}
      {activeTab === 'detections' && (
        <AnimatePresence>
          {selected && (
            <motion.div
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: 10 }}
              className="glass-panel p-6 border border-blue-500/20"
            >
              <div className="flex items-center justify-between mb-4">
                <h3 className="text-lg font-bold text-white">Forensic Detail — @{selected.username}</h3>
                <div className="flex items-center gap-3">
                  <button 
                    onClick={() => navigate(`/investigation?username=${selected.username}`)}
                    className="px-3 py-1 bg-blue-600 hover:bg-blue-500 text-white rounded text-xs font-semibold flex items-center gap-1 transition-colors"
                  >
                    <Search className="w-3.5 h-3.5" /> Re-Analyze Live
                  </button>
                  <button onClick={() => setSelected(null)} className="text-slate-400 hover:text-white text-xs">✕ Close</button>
                </div>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                <div>
                  <p className="text-xs text-slate-400 mb-2 uppercase tracking-wider">Behavioral Summary</p>
                  <div className="text-sm text-slate-300 bg-slate-800/50 rounded-lg p-3 whitespace-pre-line leading-relaxed max-h-48 overflow-y-auto">
                    {selected.behavioral_summary || 'No summary available.'}
                  </div>
                </div>
                <div className="space-y-3">
                  <div>
                    <p className="text-xs text-slate-400 mb-2 uppercase tracking-wider">Ensemble Contributions</p>
                    {selected.model_contributions && Object.entries(selected.model_contributions)
                      .filter(([k]) => !k.startsWith('_'))
                      .map(([k, v]: any) => (
                        <div key={k} className="flex items-center gap-2 mb-1.5">
                          <span className="text-xs text-slate-400 w-40 truncate">{k.replace('_pct', '').replace(/_/g, ' ')}</span>
                          <div className="flex-1 h-2 bg-slate-800 rounded-full overflow-hidden">
                            <div className="h-full bg-blue-500 rounded-full" style={{ width: `${v}%` }} />
                          </div>
                          <span className="text-xs font-mono text-white w-10 text-right">{v}%</span>
                        </div>
                      ))}
                  </div>
                  {selected.top_factors?.length > 0 && (
                    <div>
                      <p className="text-xs text-slate-400 mb-2 uppercase tracking-wider">Top SHAP Factors</p>
                      {selected.top_factors.slice(0, 4).map((f: any) => (
                        <div key={f.feature} className="flex justify-between text-xs py-1 border-b border-slate-800">
                          <span className="text-slate-300">{f.feature?.replace(/_/g, ' ')}</span>
                          <span className={f.contribution > 0 ? 'text-red-400' : 'text-blue-400'}>{f.contribution > 0 ? '+' : ''}{f.contribution?.toFixed(4)}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      )}

      {/* Pagination (Detections only) */}
      {activeTab === 'detections' && totalPages > 1 && (
        <div className="flex justify-center gap-2">
          {Array.from({ length: totalPages }, (_, i) => i + 1).map(p => (
            <button
              key={p}
              onClick={() => setPage(p)}
              className={`w-8 h-8 rounded text-sm transition-colors ${p === page ? 'bg-blue-600 text-white' : 'bg-slate-800 text-slate-400 hover:bg-slate-700'}`}
            >
              {p}
            </button>
          ))}
        </div>
      )}

      {/* Report Preview Modal */}
      {isPreviewOpen && previewReportData && (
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
                  {previewReportData.platform.toUpperCase()}
                </span>
              </h3>
              <p className="text-xs text-slate-500 mt-1 font-mono">Case ID: {previewReportData.investigation_id}</p>
            </div>

            <div className="space-y-5">
              {/* Executive Summary */}
              <div className="p-4 bg-slate-950/60 rounded-lg border border-slate-800 space-y-3">
                <h4 className="text-xs font-bold uppercase tracking-wider text-cyan-400">EXECUTIVE SUMMARY</h4>
                <div className="grid grid-cols-3 gap-y-2 gap-x-4 text-sm">
                  <span className="text-slate-500 font-medium">Account:</span>
                  <span className="col-span-2 text-white font-mono">{previewReportData.username}</span>
                  
                  <span className="text-slate-500 font-medium">Prediction:</span>
                  <span className="col-span-2 text-white font-semibold">{previewReportData.report_data?.display_label}</span>
                  
                  <span className="text-slate-500 font-medium">Confidence:</span>
                  <span className="col-span-2 text-white font-mono">
                    {typeof previewReportData.confidence === 'number' 
                      ? `${(previewReportData.confidence * 100).toFixed(1)}%` 
                      : previewReportData.confidence}
                  </span>
                  
                  <span className="text-slate-500 font-medium">Risk Level:</span>
                  <span className="col-span-2 text-white">{previewReportData.risk_level}</span>
                  
                  <span className="text-slate-500 font-medium">Recommendation:</span>
                  <span className="col-span-2 text-slate-300">
                    {previewReportData.prediction === 'genuine_user' 
                      ? 'No suspicious automated behavior detected.' 
                      : 'Analyst review required. Monitor posting trends and restrict account access.'}
                  </span>
                </div>
              </div>

              {/* Profile Details */}
              <div className="space-y-2">
                <h4 className="text-xs font-bold uppercase tracking-wider text-cyan-400">Profile Metrics</h4>
                <div className="grid grid-cols-2 gap-3 text-xs bg-slate-800 p-3 rounded-lg border border-slate-800">
                  <div className="flex justify-between py-1 border-b border-slate-800/40">
                    <span className="text-slate-500">Followers:</span>
                    <span className="text-slate-200 font-mono">{(previewReportData.report_data?.profile?.followers || 0).toLocaleString()}</span>
                  </div>
                  <div className="flex justify-between py-1 border-b border-slate-800/40">
                    <span className="text-slate-500">Following:</span>
                    <span className="text-slate-200 font-mono">{(previewReportData.report_data?.profile?.following || 0).toLocaleString()}</span>
                  </div>
                  <div className="flex justify-between py-1 border-b border-slate-800/40">
                    <span className="text-slate-500">Posts Count:</span>
                    <span className="text-slate-200 font-mono">{(previewReportData.report_data?.profile?.statuses || 0).toLocaleString()}</span>
                  </div>
                  <div className="flex justify-between py-1 border-b border-slate-800/40">
                    <span className="text-slate-500">Verified status:</span>
                    <span className="text-slate-200">{previewReportData.report_data?.profile?.verified ? "Verified" : "Unverified"}</span>
                  </div>
                </div>
              </div>

              {/* Narrative Summary */}
              <div className="space-y-2">
                <h4 className="text-xs font-bold uppercase tracking-wider text-cyan-400">Narrative Analysis</h4>
                <p className="text-xs text-slate-300 bg-slate-950/20 p-3 rounded-lg border border-slate-800/60 whitespace-pre-line leading-relaxed">
                  {previewReportData.report_data?.behavioral_summary}
                </p>
              </div>
            </div>

            <div className="flex justify-end gap-3 pt-4 border-t border-slate-800">
              <button 
                onClick={() => navigate(`/investigation?username=${previewReportData.username}`)}
                className="px-4 py-2 bg-blue-600 hover:bg-blue-500 text-white rounded-lg text-sm transition-colors flex items-center gap-1.5"
              >
                <Search className="w-4 h-4" /> Re-Analyze Profile
              </button>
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
