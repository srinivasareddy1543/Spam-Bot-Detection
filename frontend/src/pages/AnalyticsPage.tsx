import React from 'react';
import { motion } from 'framer-motion';
import { LineChart, Line, AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend } from 'recharts';
import { TrendingUp, Users, Activity, ShieldAlert } from 'lucide-react';

export default function AnalyticsPage() {
  // Mock time-series data for daily threats
  const threatTrends = Array.from({ length: 30 }).map((_, i) => ({
    date: `May ${i + 1}`,
    'Social Spambots': Math.floor(Math.random() * 500) + 200,
    'Fake Followers': Math.floor(Math.random() * 300) + 100,
    'Traditional Bots': Math.floor(Math.random() * 150) + 50,
  }));

  const apiLatency = Array.from({ length: 24 }).map((_, i) => ({
    time: `${i}:00`,
    latency: Math.random() * 40 + 80 // ms
  }));

  return (
    <div className="p-8 max-w-7xl mx-auto space-y-8">
      <header>
        <h2 className="text-3xl font-bold text-white tracking-tight">Platform Analytics</h2>
        <p className="text-slate-400 mt-2">Real-time threat intelligence and API utilization metrics.</p>
      </header>

      <div className="grid grid-cols-1 md:grid-cols-4 gap-6">
        <div className="glass-panel p-6 border-blue-500/20">
          <div className="flex items-center gap-3 mb-2">
            <Activity className="w-5 h-5 text-blue-400" />
            <h3 className="font-semibold text-slate-300">Total Scans (30d)</h3>
          </div>
          <p className="text-2xl font-bold text-white mt-1">1.2M</p>
          <p className="text-xs text-green-400 mt-2">↑ 12% vs last month</p>
        </div>
        <div className="glass-panel p-6 border-red-500/20">
          <div className="flex items-center gap-3 mb-2">
            <ShieldAlert className="w-5 h-5 text-red-400" />
            <h3 className="font-semibold text-slate-300">Threats Prevented</h3>
          </div>
          <p className="text-2xl font-bold text-white mt-1">342.5K</p>
          <p className="text-xs text-slate-400 mt-2">28.5% malicious rate</p>
        </div>
        <div className="glass-panel p-6 border-purple-500/20">
          <div className="flex items-center gap-3 mb-2">
            <Users className="w-5 h-5 text-purple-400" />
            <h3 className="font-semibold text-slate-300">Active API Keys</h3>
          </div>
          <p className="text-2xl font-bold text-white mt-1">45</p>
          <p className="text-xs text-slate-400 mt-2">Enterprise integrations</p>
        </div>
        <div className="glass-panel p-6 border-green-500/20">
          <div className="flex items-center gap-3 mb-2">
            <TrendingUp className="w-5 h-5 text-green-400" />
            <h3 className="font-semibold text-slate-300">Avg Latency</h3>
          </div>
          <p className="text-2xl font-bold text-white mt-1">94ms</p>
          <p className="text-xs text-green-400 mt-2">Global edge optimized</p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        <motion.div 
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          className="glass-panel p-6 h-96"
        >
          <h3 className="text-lg font-semibold text-white mb-6">Threat Volume (30 Day Trend)</h3>
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={threatTrends} margin={{ top: 10, right: 10, left: -20, bottom: 20 }}>
              <defs>
                <linearGradient id="colorSocial" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#f97316" stopOpacity={0.8}/>
                  <stop offset="95%" stopColor="#f97316" stopOpacity={0}/>
                </linearGradient>
                <linearGradient id="colorFake" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#a855f7" stopOpacity={0.8}/>
                  <stop offset="95%" stopColor="#a855f7" stopOpacity={0}/>
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" vertical={false} />
              <XAxis dataKey="date" stroke="#94a3b8" tick={{ fontSize: 12 }} />
              <YAxis stroke="#94a3b8" tick={{ fontSize: 12 }} />
              <Tooltip 
                contentStyle={{ backgroundColor: 'rgba(15, 23, 42, 0.95)', borderColor: '#334155', borderRadius: '8px', color: '#f8fafc' }}
              />
              <Legend verticalAlign="top" height={36}/>
              <Area type="monotone" dataKey="Social Spambots" stroke="#f97316" fillOpacity={1} fill="url(#colorSocial)" />
              <Area type="monotone" dataKey="Fake Followers" stroke="#a855f7" fillOpacity={1} fill="url(#colorFake)" />
            </AreaChart>
          </ResponsiveContainer>
        </motion.div>

        <motion.div 
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.2 }}
          className="glass-panel p-6 h-96"
        >
          <h3 className="text-lg font-semibold text-white mb-6">API Inference Latency (24h)</h3>
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={apiLatency} margin={{ top: 10, right: 10, left: -20, bottom: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" vertical={false} />
              <XAxis dataKey="time" stroke="#94a3b8" tick={{ fontSize: 12 }} />
              <YAxis stroke="#94a3b8" tick={{ fontSize: 12 }} domain={[0, 200]} />
              <Tooltip 
                contentStyle={{ backgroundColor: 'rgba(15, 23, 42, 0.95)', borderColor: '#334155', borderRadius: '8px', color: '#f8fafc' }}
                formatter={(value: number) => [`${value.toFixed(0)} ms`, 'Latency']}
              />
              <Line type="monotone" dataKey="latency" stroke="#3b82f6" strokeWidth={3} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </motion.div>
      </div>
    </div>
  );
}
