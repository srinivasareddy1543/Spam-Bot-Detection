import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { ShieldAlert, Users, Activity, Target } from 'lucide-react';
import { AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';

const mockData = [
  { name: 'Mon', bots: 4000, genuine: 2400 },
  { name: 'Tue', bots: 3000, genuine: 1398 },
  { name: 'Wed', bots: 2000, genuine: 9800 },
  { name: 'Thu', bots: 2780, genuine: 3908 },
  { name: 'Fri', bots: 1890, genuine: 4800 },
  { name: 'Sat', bots: 2390, genuine: 3800 },
  { name: 'Sun', bots: 3490, genuine: 4300 },
];

export default function DashboardOverview() {
  const [liveStats, setLiveStats] = useState({
    total_analyzed: 0,
    bots_detected: 0,
    avg_confidence: 0,
    active_clusters: 0
  });

  useEffect(() => {
    fetch('http://localhost:8000/api/analytics/overview')
      .then(res => res.json())
      .then(data => setLiveStats(data))
      .catch(err => console.error("Failed to load live stats", err));
  }, []);

  const stats = [
    { label: 'Total Analyzed', value: liveStats.total_analyzed.toLocaleString(), icon: Users, color: 'text-blue-400', bg: 'bg-blue-400/10' },
    { label: 'Bots Detected', value: liveStats.bots_detected.toLocaleString(), icon: ShieldAlert, color: 'text-red-400', bg: 'bg-red-400/10' },
    { label: 'Avg Confidence', value: `${(liveStats.avg_confidence * 100).toFixed(1)}%`, icon: Target, color: 'text-green-400', bg: 'bg-green-400/10' },
    { label: 'Active Clusters', value: liveStats.active_clusters, icon: Activity, color: 'text-purple-400', bg: 'bg-purple-400/10' },
  ];

  return (
    <div className="p-8 space-y-8">
      <header>
        <h2 className="text-3xl font-bold text-white tracking-tight">Intelligence Overview</h2>
        <p className="text-slate-400 mt-2">Real-time hybrid AI analysis and anomaly detection.</p>
      </header>

      {/* Metrics Row */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
        {stats.map((stat, i) => (
          <motion.div 
            key={stat.label}
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: i * 0.1 }}
            className="glass-card p-6 flex items-start justify-between"
          >
            <div>
              <p className="text-sm font-medium text-slate-400">{stat.label}</p>
              <h3 className="text-3xl font-bold text-white mt-2">{stat.value}</h3>
            </div>
            <div className={`p-3 rounded-lg ${stat.bg}`}>
              <stat.icon className={`w-6 h-6 ${stat.color}`} />
            </div>
          </motion.div>
        ))}
      </div>

      {/* Main Chart area */}
      <motion.div 
        initial={{ opacity: 0, scale: 0.95 }}
        animate={{ opacity: 1, scale: 1 }}
        transition={{ delay: 0.4 }}
        className="glass-panel p-6 h-96"
      >
        <h3 className="text-lg font-semibold text-white mb-6">Detection Trends</h3>
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={mockData} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
            <defs>
              <linearGradient id="colorBots" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor="#ef4444" stopOpacity={0.3}/>
                <stop offset="95%" stopColor="#ef4444" stopOpacity={0}/>
              </linearGradient>
              <linearGradient id="colorGen" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.3}/>
                <stop offset="95%" stopColor="#3b82f6" stopOpacity={0}/>
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="#334155" vertical={false} />
            <XAxis dataKey="name" stroke="#94a3b8" />
            <YAxis stroke="#94a3b8" />
            <Tooltip 
              contentStyle={{ backgroundColor: 'rgba(15, 23, 42, 0.9)', borderColor: '#334155', borderRadius: '8px' }}
              itemStyle={{ color: '#e2e8f0' }}
            />
            <Area type="monotone" dataKey="bots" stroke="#ef4444" fillOpacity={1} fill="url(#colorBots)" />
            <Area type="monotone" dataKey="genuine" stroke="#3b82f6" fillOpacity={1} fill="url(#colorGen)" />
          </AreaChart>
        </ResponsiveContainer>
      </motion.div>
    </div>
  );
}
