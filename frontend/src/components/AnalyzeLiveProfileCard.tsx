import { AnimatePresence, motion } from 'framer-motion';
import { AlertCircle, Camera, CheckCircle2, Globe, Loader2, Search, Zap } from 'lucide-react';
import { useEffect, useState } from 'react';

export default function AnalyzeLiveProfileCard({ onAnalyze, initialValue = '' }: { onAnalyze?: (data: any) => void; initialValue?: string }) {
  const [inputValue, setInputValue] = useState(initialValue);
  const [shouldAutoAnalyze, setShouldAutoAnalyze] = useState(!!initialValue);
  const [validationState, setValidationState] = useState<'idle' | 'validating' | 'valid' | 'invalid'>('idle');
  const [validationResult, setValidationResult] = useState<any>(null);
  const [errorMsg, setErrorMsg] = useState('');
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [loadingStep, setLoadingStep] = useState(0);
  const [analysisError, setAnalysisError] = useState<string | null>(null);

  useEffect(() => {
    if (initialValue) {
      setInputValue(initialValue);
      setShouldAutoAnalyze(true);
    }
  }, [initialValue]);

  // Debounced live validation
  useEffect(() => {
    if (!inputValue) {
      setValidationState('idle');
      setValidationResult(null);
      setErrorMsg('');
      setAnalysisError(null);
      return;
    }

    const timer = setTimeout(async () => {
      setValidationState('validating');
      try {
        const res = await fetch('http://localhost:8000/api/live/validate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ input_text: inputValue })
        });
        const data = await res.json();
        if (data.success) {
          setValidationState('valid');
          setValidationResult(data);
          setErrorMsg('');
          setAnalysisError(null);
        } else {
          setValidationState('invalid');
          setValidationResult(null);
          setErrorMsg(data.detail || data.error || 'Invalid profile');
          setAnalysisError(null);
        }
      } catch {
        const trimmed = inputValue.trim();
        const clean = trimmed.replace('@','').trim();
        const lower = trimmed.toLowerCase();

        let detectedPlatform: 'twitter' | 'instagram' | 'unknown' = 'unknown';
        let profileUrl = '';
        let input_type: 'url' | 'username' = 'username';

        if (lower.includes('instagram.com')) {
          detectedPlatform = 'instagram';
          input_type = 'url';
          const match = trimmed.match(/instagram\.com\/([^/?#\s@]+)/);
          const uname = match ? match[1] : clean;
          profileUrl = `https://instagram.com/${uname}`;
        } else if (lower.includes('x.com') || lower.includes('twitter.com')) {
          detectedPlatform = 'twitter';
          input_type = 'url';
          const match = trimmed.match(/(?:x\.com|twitter\.com)\/([^/?#\s@]+)/);
          const uname = match ? match[1] : clean;
          profileUrl = `https://x.com/${uname}`;
        } else if (lower.includes('.') && lower.includes('/')) {
          detectedPlatform = 'instagram';
          profileUrl = `https://instagram.com/${clean}`;
        } else if (clean.length > 0 && clean.length <= 30 && /^[a-zA-Z0-9_.]+$/.test(clean)) {
          setValidationState('invalid');
          setValidationResult(null);
          setErrorMsg('Backend validation unavailable (BACKEND_UNAVAILABLE). Start the backend server or include a full URL (e.g. https://instagram.com/username).');
          return;
        }

        if (detectedPlatform === 'unknown') {
          setValidationState('invalid');
          setValidationResult(null);
          setErrorMsg('Could not reach the backend and could not auto-detect the platform. Please enter a full profile URL.');
          return;
        }

        if (detectedPlatform === 'twitter' && !profileUrl) {
          profileUrl = `https://x.com/${clean}`;
        }
        if (detectedPlatform === 'instagram' && !profileUrl) {
          profileUrl = `https://instagram.com/${clean}`;
        }

        setValidationState('valid');
        setValidationResult({ platform: detectedPlatform, username: clean, normalized_handle: `@${clean}`, profile_url: profileUrl, input_type });
      }
    }, 500);

    return () => clearTimeout(timer);
  }, [inputValue]);

  const handleAnalyze = async () => {
    if (validationState !== 'valid') return;
    setIsAnalyzing(true);
    setLoadingStep(1);
    setAnalysisError(null);
    setErrorMsg('');

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 300000);

    const errorContext: Record<string, string> = {
      CONFIGURATION_ERROR: 'Backend configuration error. Verify API keys in backend/.env and restart the server.',
      INSTAGRAM_API_ERROR: 'The Instagram data provider could not retrieve the profile.',
      RATE_LIMITED: 'The data provider has rate-limited this request. Try again later.',
      PRIVATE_PROFILE: 'This profile is private — no public data is available for analysis.',
      PROFILE_NOT_FOUND: 'This profile was not found. Check the username/URL and try again.',
      AUTHENTICATION_ERROR: 'Authentication with the data provider failed.',
      FEATURE_EXTRACTION_ERROR: 'Profile data was retrieved but could not be converted to model features.',
      MODEL_ERROR: 'The ML model could not perform inference.',
      SHAP_ERROR: 'SHAP explanation generation failed.',
      DATABASE_ERROR: 'Saving the investigation to the database failed.',
      UNSUPPORTED_PLATFORM: 'This social platform is not currently supported by the data pipeline.',
      BACKEND_UNAVAILABLE: 'The backend server is not reachable.',
      INVALID_URL: 'The URL entered is not a valid social-media profile link.',
      INVALID_USERNAME: 'The username entered is not a valid handle.',
    };

    // Animate through UX steps while inference runs concurrently
    const animateSteps = async () => {
      const delays = [600, 700, 700, 600, 600, 500];
      for (let i = 0; i < delays.length; i++) {
        await new Promise(r => setTimeout(r, delays[i]));
        if (controller.signal.aborted) return;
        setLoadingStep(i + 2);
      }
    };

    try {
      const [response] = await Promise.all([
        fetch('http://localhost:8000/api/live/analyze', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ input: inputValue }),
          signal: controller.signal,
        }),
        animateSteps(),
      ]);

      const inferenceResult = await response.json();

      if (!response.ok) {
        const detail = inferenceResult?.detail;
        const detailIsObject = typeof detail === 'object' && detail !== null;
        const topLevelErrorCode = inferenceResult?.error_code;
        const errorCode: string =
          (topLevelErrorCode !== undefined && topLevelErrorCode !== null && topLevelErrorCode !== ''
            ? topLevelErrorCode
            : (detailIsObject ? ((detail as any)?.error_code ?? '') : ''));
        const baseError =
          inferenceResult?.error ??
          (detailIsObject ? (detail as any)?.error : undefined) ??
          (detailIsObject ? (detail as any)?.detail : undefined) ??
          (typeof detail === 'string' && detail ? detail : undefined) ??
          inferenceResult?.detail ??
          'Hybrid AI pipeline failed.';

        const contextual = errorCode && errorContext[errorCode]
          ? `${baseError} — ${errorContext[errorCode]}`
          : baseError;

        if (errorCode === 'INVALID_URL' || errorCode === 'INVALID_USERNAME') {
          setValidationState('invalid');
          setErrorMsg(contextual);
        } else {
          setAnalysisError(contextual);
        }
        return;
      }

      if (!inferenceResult.success && inferenceResult.detail) {
        const errCode = inferenceResult.error_code ?? '';
        const msg = errCode && errorContext[errCode]
          ? `${inferenceResult.detail} — ${errorContext[errCode]}`
          : inferenceResult.detail;
        setAnalysisError(msg);
        return;
      }

      clearTimeout(timeoutId);
      setIsAnalyzing(false);
      setLoadingStep(0);
      setAnalysisError(null);
      if (onAnalyze) onAnalyze(inferenceResult);

    } catch (err: any) {
      clearTimeout(timeoutId);
      setIsAnalyzing(false);
      setLoadingStep(0);

      let message: string;
      if (err?.name === 'AbortError' || err?.code === 20) {
        message = 'Request timed out after 5 minutes — the data provider may be rate-limited or undergoing a cold start. Click Retry.';
      } else if (typeof err?.message === 'string' && (
        err.message.toLowerCase().includes('cors') ||
        err.message.toLowerCase().includes('fetch') ||
        err.message.toLowerCase().includes('network') ||
        err.message.toLowerCase().includes('failed to fetch')
      )) {
        message = `${errorContext.BACKEND_UNAVAILABLE} (${err.message})`;
      } else {
        message = err?.message || 'Hybrid AI pipeline failed. Check backend is running.';
      }

      setAnalysisError(message);
    }
  };

  useEffect(() => {
    if (validationState === 'valid' && shouldAutoAnalyze && !isAnalyzing) {
      setShouldAutoAnalyze(false);
      handleAnalyze();
    }
  }, [validationState, shouldAutoAnalyze, isAnalyzing]);

  const renderPlatformIcon = (platform: string) => {
    switch (platform) {
      case 'twitter': return <Globe className="w-5 h-5 text-blue-400" />;
      case 'instagram': return <Camera className="w-5 h-5 text-pink-400" />;
      default: return <Globe className="w-5 h-5 text-slate-400" />;
    }
  };

  const getLoadingMessage = () => {
    switch (loadingStep) {
      case 1: return 'Fetching live social profile via Provider...';
      case 2: return 'Extracting behavioral intelligence signals...';
      case 3: return 'Computing temporal activity patterns...';
      case 4: return 'Generating semantic spam indicators...';
      case 5: return 'Validating feature consistency schema (28 features)...';
      case 6: return 'Running CatBoost + Ensemble inference...';
      case 7: return 'Generating SHAP forensic explanation...';
      default: return 'Finalizing analysis...';
    }
  };

  const progressPct = loadingStep > 0 ? Math.min((loadingStep / 7) * 100, 95) : 0;

  return (
    <div className="glass-panel p-6 border-blue-500/30">
      <div className="flex items-center gap-3 mb-2">
        <Zap className="w-5 h-5 text-blue-400" />
        <h3 className="text-xl font-bold text-white">Analyze Live Profile</h3>
      </div>
      <p className="text-sm text-slate-400 mb-6">
        Enter a username or URL — the Hybrid AI pipeline will extract features, run CatBoost inference and generate SHAP forensics in real-time.
      </p>

      <div className="space-y-4">
        <div className="relative">
          <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none">
            {validationState === 'valid' && validationResult
              ? renderPlatformIcon(validationResult.platform)
              : <Search className="h-5 w-5 text-slate-500" />}
          </div>
          <input
            type="text"
            disabled={isAnalyzing}
            className={`block w-full pl-10 pr-10 py-3 bg-slate-900 border rounded-lg text-white placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-blue-500 transition-all ${
              validationState === 'invalid' ? 'border-red-500/50' :
              validationState === 'valid'   ? 'border-green-500/50' :
              'border-slate-700'
            } ${isAnalyzing ? 'opacity-60' : ''}`}
            placeholder="e.g., https://instagram.com/username, https://x.com/username, or @username"
            value={inputValue}
            onChange={e => setInputValue(e.target.value)}
          />
          <div className="absolute inset-y-0 right-0 pr-3 flex items-center">
            {validationState === 'validating' && <Loader2 className="h-5 w-5 text-blue-400 animate-spin" />}
            {validationState === 'valid'      && !isAnalyzing && <CheckCircle2 className="h-5 w-5 text-green-400" />}
            {validationState === 'invalid'    && <AlertCircle  className="h-5 w-5 text-red-400" />}
          </div>
        </div>

        <AnimatePresence>
          {validationState === 'invalid' && (
            <motion.p
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: 'auto' }}
              exit={{ opacity: 0, height: 0 }}
              className="text-sm text-red-400"
            >
              {errorMsg}
            </motion.p>
          )}

          {analysisError && !isAnalyzing && (
            <motion.div
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: 'auto' }}
              exit={{ opacity: 0, height: 0 }}
              className="bg-amber-500/10 border border-amber-500/30 p-3 rounded-lg"
            >
              <div className="flex items-start gap-2">
                <AlertCircle className="w-4 h-4 text-amber-400 flex-shrink-0 mt-0.5" />
                <div className="text-sm text-amber-200 whitespace-pre-wrap break-words">
                  {analysisError}
                </div>
              </div>
              <p className="text-xs text-slate-400 mt-2 pl-6">
                You may click <span className="text-amber-300 font-semibold">Initiate Forensic Analysis</span> again to retry.
              </p>
            </motion.div>
          )}

          {validationState === 'valid' && validationResult && !isAnalyzing && (
            <motion.div
              initial={{ opacity: 0, y: -8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              className="bg-slate-800/50 p-3 rounded-lg border border-slate-700"
            >
              <div className="flex justify-between items-center mb-1">
                <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Detected Target</span>
                <span className="text-xs bg-slate-900 px-2 py-0.5 rounded text-slate-300">{validationResult.input_type}</span>
              </div>
              <p className="text-white font-mono text-sm">{validationResult.normalized_handle}</p>
              {validationResult.profile_url && (
                <p className="text-blue-400 text-xs mt-0.5 truncate">{validationResult.profile_url}</p>
              )}
            </motion.div>
          )}
        </AnimatePresence>

        {/* Animated loading progress */}
        {isAnalyzing && (
          <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="space-y-2">
            <div className="flex items-center gap-2 text-sm text-blue-300">
              <Loader2 className="w-4 h-4 animate-spin flex-shrink-0" />
              <span className="truncate">{getLoadingMessage()}</span>
            </div>
            <div className="w-full bg-slate-800 rounded-full h-1.5 overflow-hidden">
              <motion.div
                className="h-full bg-gradient-to-r from-blue-600 to-cyan-400 rounded-full"
                animate={{ width: `${progressPct}%` }}
                transition={{ duration: 0.5, ease: 'easeOut' }}
              />
            </div>
            <p className="text-xs text-slate-500 text-right">{Math.round(progressPct)}% complete</p>
          </motion.div>
        )}

        <button
          onClick={handleAnalyze}
          disabled={validationState !== 'valid' || isAnalyzing}
          className={`w-full py-3 px-4 rounded-lg font-semibold flex justify-center items-center gap-2 transition-all duration-300 ${
            validationState === 'valid' && !isAnalyzing
              ? 'bg-blue-600 hover:bg-blue-500 text-white shadow-[0_0_20px_rgba(37,99,235,0.4)] hover:shadow-[0_0_30px_rgba(37,99,235,0.6)]'
              : 'bg-slate-800 text-slate-500 cursor-not-allowed'
          }`}
        >
          {isAnalyzing ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" />
              Analyzing...
            </>
          ) : (
            <>
              <Zap className="w-4 h-4" />
              Initiate Forensic Analysis
            </>
          )}
        </button>
      </div>
    </div>
  );
}
