import React from 'react';
import { motion } from 'framer-motion';
import { Server, Cpu, HardDrive, Network, CheckCircle2, AlertTriangle } from 'lucide-react';
import { AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';

export default function MonitoringPage() {
  // Mock time-series data for system load
  const systemLoad = Array.from({ length: 60 }).map((_, i) => ({
    time: `-${60 - i}m`,
    cpu: Math.random() * 20 + 30, // 30-50% base
    gpu: Math.random() * 40 + 40, // 40-80% base
    ram: Math.random() * 10 + 70, // 70-80% base
  }));

  const nodes = [
    { name: 'API Gateway (FastAPI)', status: 'healthy', uptime: '99.99%', load: '12%' },
    { name: 'CatBoost Engine', status: 'healthy', uptime: '99.99%', load: '45%' },
    { name: 'DistilBERT (ONNX)', status: 'warning', uptime: '99.95%', load: '88%' },
    { name: 'GraphSAGE Server', status: 'healthy', uptime: '99.98%', load: '34%' },
    { name: 'Redis Cache', status: 'healthy', uptime: '100%', load: '5%' },
    { name: 'PostgreSQL Main', status: 'healthy', uptime: '99.99%', load: '22%' },
  ];

  return (
    <div className="p-8 max-w-7xl mx-auto space-y-8">
      <header className="flex justify-between items-start">
        <div>
          <h2 className="text-3xl font-bold text-white tracking-tight">System Monitoring</h2>
          <p className="text-slate-400 mt-2">Real-time infrastructure health and inference node telemetry.</p>
        </div>
        <div className="flex items-center gap-2 px-4 py-2 bg-green-500/10 border border-green-500/30 rounded-lg text-green-400">
          <span className="relative flex h-3 w-3">
            <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-green-400 opacity-75"></span>
            <span className="relative inline-flex rounded-full h-3 w-3 bg-green-500"></span>
          </span>
          All Systems Operational
        </div>
      </header>

      <div className="grid grid-cols-1 md:grid-cols-4 gap-6">
        <div className="glass-panel p-6 border-slate-700/50">
          <div className="flex justify-between items-start mb-4">
            <div className="flex items-center gap-3">
              <Cpu className="w-5 h-5 text-blue-400" />
              <h3 className="font-semibold text-slate-300">GPU Cluster Load</h3>
            </div>
          </div>
          <p className="text-3xl font-bold text-white">64.2%</p>
          <div className="w-full bg-slate-800 rounded-full h-1.5 mt-4">
            <div className="bg-blue-500 h-1.5 rounded-full" style={{ width: '64%' }}></div>
          </div>
        </div>

        <div className="glass-panel p-6 border-slate-700/50">
          <div className="flex justify-between items-start mb-4">
            <div className="flex items-center gap-3">
              <Server className="w-5 h-5 text-purple-400" />
              <h3 className="font-semibold text-slate-300">CPU Utilization</h3>
            </div>
          </div>
          <p className="text-3xl font-bold text-white">38.5%</p>
          <div className="w-full bg-slate-800 rounded-full h-1.5 mt-4">
            <div className="bg-purple-500 h-1.5 rounded-full" style={{ width: '38%' }}></div>
          </div>
        </div>

        <div className="glass-panel p-6 border-slate-700/50">
          <div className="flex justify-between items-start mb-4">
            <div className="flex items-center gap-3">
              <HardDrive className="w-5 h-5 text-green-400" />
              <h3 className="font-semibold text-slate-300">Memory (RAM)</h3>
            </div>
          </div>
          <p className="text-3xl font-bold text-white">76.8%</p>
          <div className="w-full bg-slate-800 rounded-full h-1.5 mt-4">
            <div className="bg-green-500 h-1.5 rounded-full" style={{ width: '76%' }}></div>
          </div>
        </div>

        <div className="glass-panel p-6 border-slate-700/50">
          <div className="flex justify-between items-start mb-4">
            <div className="flex items-center gap-3">
              <Network className="w-5 h-5 text-orange-400" />
              <h3 className="font-semibold text-slate-300">Network I/O</h3>
            </div>
          </div>
          <p className="text-3xl font-bold text-white">245 MB/s</p>
          <div className="w-full bg-slate-800 rounded-full h-1.5 mt-4">
            <div className="bg-orange-500 h-1.5 rounded-full" style={{ width: '45%' }}></div>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        {/* Node Health Status */}
        <motion.div 
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          className="glass-panel p-6 lg:col-span-1"
        >
          <h3 className="text-lg font-semibold text-white mb-6">Microservice Nodes</h3>
          <div className="space-y-4">
            {nodes.map((node, i) => (
              <div key={i} className="flex items-center justify-between p-3 bg-slate-900/50 rounded-lg border border-slate-700/50">
                <div className="flex items-center gap-3">
                  {node.status === 'healthy' ? (
                    <CheckCircle2 className="w-4 h-4 text-green-400" />
                  ) : (
                    <AlertTriangle className="w-4 h-4 text-yellow-400 animate-pulse" />
                  )}
                  <span className="text-sm font-medium text-slate-300">{node.name}</span>
                </div>
                <div className="flex items-center gap-4 text-xs">
                  <span className="text-slate-500">{node.uptime}</span>
                  <span className={node.status === 'healthy' ? 'text-green-400' : 'text-yellow-400'}>{node.load}</span>
                </div>
              </div>
            ))}
          </div>
        </motion.div>

        {/* Real-time Load Chart */}
        <motion.div 
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.2 }}
          className="glass-panel p-6 lg:col-span-2 h-[450px]"
        >
          <div className="flex justify-between items-center mb-6">
            <h3 className="text-lg font-semibold text-white">Hardware Telemetry (Last 60 Minutes)</h3>
            <div className="flex gap-4 text-xs font-medium">
              <div className="flex items-center gap-1"><div className="w-2 h-2 rounded-full bg-blue-500"></div> GPU</div>
              <div className="flex items-center gap-1"><div className="w-2 h-2 rounded-full bg-green-500"></div> RAM</div>
              <div className="flex items-center gap-1"><div className="w-2 h-2 rounded-full bg-purple-500"></div> CPU</div>
            </div>
          </div>
          
          <ResponsiveContainer width="100%" height="90%">
            <AreaChart data={systemLoad} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
              <defs>
                <linearGradient id="colorGpu" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.5}/>
                  <stop offset="95%" stopColor="#3b82f6" stopOpacity={0}/>
                </linearGradient>
                <linearGradient id="colorCpu" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#a855f7" stopOpacity={0.3}/>
                  <stop offset="95%" stopColor="#a855f7" stopOpacity={0}/>
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
              <XAxis dataKey="time" stroke="#64748b" tick={{ fontSize: 12 }} />
              <YAxis stroke="#64748b" tick={{ fontSize: 12 }} domain={[0, 100]} />
              <Tooltip 
                contentStyle={{ backgroundColor: 'rgba(15, 23, 42, 0.95)', borderColor: '#334155', borderRadius: '8px', color: '#f8fafc' }}
                formatter={(value: number) => [`${value.toFixed(1)}%`, 'Utilization']}
              />
              <Area type="monotone" dataKey="gpu" stroke="#3b82f6" fillOpacity={1} fill="url(#colorGpu)" />
              <Area type="monotone" dataKey="ram" stroke="#22c55e" fillOpacity={0} strokeDasharray="5 5" />
              <Area type="monotone" dataKey="cpu" stroke="#a855f7" fillOpacity={1} fill="url(#colorCpu)" />
            </AreaChart>
          </ResponsiveContainer>
        </motion.div>
      </div>
    </div>
  );
}
