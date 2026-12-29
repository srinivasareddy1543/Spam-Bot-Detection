import React from 'react';
import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom';
import MainLayout from './layouts/MainLayout';
import DashboardOverview from './pages/DashboardOverview';
import InvestigationPage from './pages/InvestigationPage';
import LandingPage from './pages/LandingPage';
import PerformancePage from './pages/PerformancePage';
import GraphIntelligencePage from './pages/GraphIntelligencePage';
import XAIPage from './pages/XAIPage';
import AnalyticsPage from './pages/AnalyticsPage';
import MonitoringPage from './pages/MonitoringPage';
import HistoryPage from './pages/HistoryPage';

function App() {
  return (
    <Router>
      <Routes>
        <Route path="/" element={<LandingPage />} />
        <Route element={<MainLayout />}>
          <Route path="dashboard" element={<DashboardOverview />} />
          <Route path="investigation" element={<InvestigationPage />} />
          <Route path="performance" element={<PerformancePage />} />
          <Route path="graph" element={<GraphIntelligencePage />} />
          <Route path="xai" element={<XAIPage />} />
          <Route path="analytics" element={<AnalyticsPage />} />
          <Route path="monitoring" element={<MonitoringPage />} />
          <Route path="history" element={<HistoryPage />} />
        </Route>
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Router>
  );
}

export default App;
