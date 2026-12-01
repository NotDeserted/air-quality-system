import { useState, useEffect, useCallback } from 'react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  ReferenceLine,
} from 'recharts';
import {
  Activity,
  Wind,
  Thermometer,
  MapPin,
  RefreshCw,
  BrainCircuit,
  AlertTriangle,
  Gauge,
  HelpCircle,
  X,
  ShieldCheck,
  Code2,
  ArrowUpRight,
  ArrowDownRight,
} from 'lucide-react';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';

// Ustawowe poziomy dopuszczalne i skale Polskiego Indeksu Jakości Powietrza GIOŚ
const GIOS_STANDARDS = {
  pm10: {
    name: 'PM10',
    permissibleValue: 50,
    permissibleLabel: 'Poziom dopuszczalny (dobowy): 50 µg/m³',
    infoValue: 100,
    alarmValue: 150,
    levels: [
      { label: 'Bardzo dobry', range: '0 – 20', max: 20, color: '#10b981' },
      { label: 'Dobry', range: '20,1 – 50', max: 50, color: '#22c55e' },
      { label: 'Umiarkowany', range: '50,1 – 80', max: 80, color: '#f59e0b' },
      { label: 'Dostateczny', range: '80,1 – 110', max: 110, color: '#f97316' },
      { label: 'Zły', range: '110,1 – 150', max: 150, color: '#ef4444' },
      { label: 'Bardzo zły', range: '> 150', max: Infinity, color: '#991b1b' },
    ],
  },
  no2: {
    name: 'NO2',
    permissibleValue: 200,
    permissibleLabel: 'Poziom dopuszczalny (1-godz.): 200 µg/m³',
    infoValue: null,
    alarmValue: 400,
    levels: [
      { label: 'Bardzo dobry', range: '0 – 40', max: 40, color: '#10b981' },
      { label: 'Dobry', range: '40,1 – 100', max: 100, color: '#22c55e' },
      { label: 'Umiarkowany', range: '100,1 – 150', max: 150, color: '#f59e0b' },
      { label: 'Dostateczny', range: '150,1 – 200', max: 200, color: '#f97316' },
      { label: 'Zły', range: '200,1 – 400', max: 400, color: '#ef4444' },
      { label: 'Bardzo zły', range: '> 400', max: Infinity, color: '#991b1b' },
    ],
  },
};

function getAqiStatus(param, value) {
  if (value === null || value === undefined) return { label: 'Brak danych', color: '#94a3b8' };
  const standard = GIOS_STANDARDS[param];
  const matched = standard.levels.find((lvl) => value <= lvl.max) || standard.levels[standard.levels.length - 1];
  return { label: matched.label, color: matched.color };
}

// Tłumaczenie cech technicznych modelu na język zrozumiały dla każdego użytkownika
function humanizeShapFeature(feat) {
  const { feature, actual_value: val } = feat;

  if (feature === 'pm10_lag1' || feature === 'no2_lag1') {
    const pollutant = feature.startsWith('pm10') ? 'PM10' : 'NO2';
    return {
      title: `Aktualny poziom ${pollutant} (sprzed 1h)`,
      description: `Ostatni pomiar wyniósł ${val} µg/m³ — powietrze ma dużą bezwładność`,
    };
  }
  if (feature === 'pm10_lag2' || feature === 'no2_lag2') {
    const pollutant = feature.startsWith('pm10') ? 'PM10' : 'NO2';
    return {
      title: `Poziom ${pollutant} sprzed 2 godzin`,
      description: `Wcześniejszy odczyt wynosił ${val} µg/m³`,
    };
  }
  if (feature === 'pm10_lag24' || feature === 'no2_lag24') {
    const pollutant = feature.startsWith('pm10') ? 'PM10' : 'NO2';
    return {
      title: `Poziom ${pollutant} o tej samej porze wczoraj`,
      description: `24 godziny temu stężenie wynosiło ${val} µg/m³`,
    };
  }
  if (feature === 'pm10_roll6_mean' || feature === 'no2_roll6_mean') {
    return {
      title: 'Średnie stężenie z ostatnich 6 godzin',
      description: `Krótkoterminowa średnia wynosi ${val} µg/m³`,
    };
  }
  if (feature === 'pm10_roll24_mean' || feature === 'no2_roll24_mean') {
    return {
      title: 'Średni poziom tła z ostatniej doby (24h)',
      description: `Średnia dobowa utrzymuje się na poziomie ${val} µg/m³`,
    };
  }
  if (feature === 'pm10_roll24_std' || feature === 'no2_roll24_std') {
    return {
      title: 'Wahania stężenia w ciągu ostatniej doby',
      description: val > 8 ? `Duża zmienność w ciągu 24h (±${val} µg/m³)` : `Stabilna sytuacja w ciągu 24h (±${val} µg/m³)`,
    };
  }
  if (feature === 'hour_sin' || feature === 'hour_cos') {
    return {
      title: 'Pora dnia (rytm dobowy miasta)',
      description: 'Typowy wpływ aktualnej godziny na ruch uliczny i ogrzewanie',
    };
  }
  if (feature === 'day_sin' || feature === 'day_cos') {
    return {
      title: 'Pora roku (sezonowość)',
      description: 'Wpływ bieżącego sezonu (np. okres grzewczy vs letni)',
    };
  }
  if (feature.startsWith('wind_speed')) {
    const when = feature.endsWith('lag24') ? ' (wczoraj)' : feature.includes('lag') ? ' (poprzednia godz.)' : '';
    return {
      title: `Prędkość wiatru${when}`,
      description:
        val < 8
          ? `Słaby wiatr (${val} km/h) utrudnia przewietrzanie miasta`
          : `Wiatr (${val} km/h) wspomaga rozpraszanie zanieczyszczeń`,
    };
  }
  if (feature === 'wind_x') {
    return {
      title: 'Kierunek napływu powietrza (Wschód–Zachód)',
      description: `${val >= 0 ? 'Wiatr z kierunku zachodniego' : 'Wiatr z kierunku wschodniego'} (składowa ${Math.abs(val)} km/h)`,
    };
  }
  if (feature === 'wind_y') {
    return {
      title: 'Kierunek napływu powietrza (Północ–Południe)',
      description: `${val >= 0 ? 'Wiatr z kierunku południowego' : 'Wiatr z kierunku północnego'} (składowa ${Math.abs(val)} km/h)`,
    };
  }
  if (feature.startsWith('temperature')) {
    return {
      title: 'Temperatura powietrza',
      description:
        val < 5
          ? `Niska temperatura (${val}°C) zwiększa zapotrzebowanie na ogrzewanie`
          : `Temperatura ${val}°C ogranicza emisję z ogrzewania domów`,
    };
  }
  if (feature === 'humidity') {
    return {
      title: 'Wilgotność powietrza',
      description: `Wilgotność względna wynosi ${val}%`,
    };
  }
  if (feature === 'pressure') {
    return {
      title: 'Ciśnienie atmosferyczne',
      description: `Ciśnienie na poziomie ${val} hPa`,
    };
  }

  return {
    title: feat.feature_label,
    description: `Wartość wejściowa: ${val}`,
  };
}

export default function App() {
  const [selectedParam, setSelectedParam] = useState('pm10'); // 'pm10' | 'no2'
  const [selectedModel, setSelectedModel] = useState('xgb'); // 'xgb' | 'lstm'
  const [showTechnicalXai, setShowTechnicalXai] = useState(false);

  // Stan okna pomocy (Modal: 'metrics' | 'norms' | null)
  const [helpModalTab, setHelpModalTab] = useState(null);

  const [health, setHealth] = useState(null);
  const [latest, setLatest] = useState(null);
  const [history, setHistory] = useState([]);
  const [forecast, setForecast] = useState([]);
  const [xaiData, setXaiData] = useState(null);
  const [metricsData, setMetricsData] = useState(null);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const fetchDashboardData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [healthRes, latestRes, historyRes, forecastRes, xaiRes, metricsRes] = await Promise.all([
        fetch(`${API_BASE_URL}/api/v1/health`),
        fetch(`${API_BASE_URL}/api/v1/measurements/latest`),
        fetch(`${API_BASE_URL}/api/v1/measurements/history?limit=24`),
        fetch(`${API_BASE_URL}/api/v1/predict/forecast?hours=12&model=${selectedModel}`),
        fetch(`${API_BASE_URL}/api/v1/explain/next-hour?target=${selectedParam}`),
        fetch(`${API_BASE_URL}/api/v1/models/metrics`),
      ]);

      if (!latestRes.ok || !historyRes.ok || !forecastRes.ok) {
        throw new Error('Błąd podczas pobierania danych z serwera FastAPI.');
      }

      const [healthJson, latestJson, historyJson, forecastJson, xaiJson, metricsJson] =
        await Promise.all([
          healthRes.ok ? healthRes.json() : null,
          latestRes.json(),
          historyRes.json(),
          forecastRes.json(),
          xaiRes.ok ? xaiRes.json() : null,
          metricsRes.ok ? metricsRes.json() : null,
        ]);

      setHealth(healthJson);
      setLatest(latestJson);
      setHistory(historyJson);
      setForecast(forecastJson.forecast || []);
      setXaiData(xaiJson);
      setMetricsData(metricsJson);
    } catch (err) {
      setError(err.message || 'Nie udało się połączyć z backendem API.');
    } finally {
      setLoading(false);
    }
  }, [selectedModel, selectedParam]);

  useEffect(() => {
    fetchDashboardData();
    const interval = setInterval(fetchDashboardData, 5 * 60 * 1000);
    return () => clearInterval(interval);
  }, [fetchDashboardData]);

  // Budowa danych na wykres (24h historii + punkt styku + 12h prognozy)
  const chartData = [];
  const histKey = selectedParam === 'pm10' ? 'pm10' : 'no2';
  const predKey = selectedParam === 'pm10' ? 'predicted_pm10' : 'predicted_no2';

  history.forEach((item, index) => {
    const isLastHistoryPoint = index === history.length - 1;
    const shortTime = item.timestamp.slice(11, 16);
    chartData.push({
      time: shortTime,
      fullTimestamp: item.timestamp,
      historyVal: item[histKey],
      predVal: isLastHistoryPoint ? item[histKey] : null,
    });
  });

  forecast.forEach((item) => {
    const shortTime = item.timestamp.slice(11, 16);
    chartData.push({
      time: shortTime,
      fullTimestamp: item.timestamp,
      historyVal: null,
      predVal: item[predKey],
    });
  });

  const lastHistoryTime = history.length > 0 ? history[history.length - 1].timestamp.slice(11, 16) : null;
  const pm10Aqi = getAqiStatus('pm10', latest?.pm10);
  const no2Aqi = getAqiStatus('no2', latest?.no2);
  const activeStandard = GIOS_STANDARDS[selectedParam];
  const activeCurrentValue = selectedParam === 'pm10' ? latest?.pm10 : latest?.no2;
  const activeAqi = selectedParam === 'pm10' ? pm10Aqi : no2Aqi;

  const currentParamMetrics = metricsData?.test_metrics?.find(
    (m) => m.Parametr.toLowerCase() === selectedParam
  );

  const isSystemHealthy = health?.status === 'healthy';

  // Budowa intuicyjnego podsumowania predykcji XAI jednym zdaniem
  const xaiHumanizedFeatures = xaiData?.top_features?.map((f) => ({
    ...f,
    human: humanizeShapFeature(f),
  })) || [];

  const maxAbsShap =
    xaiHumanizedFeatures.length > 0
      ? Math.max(...xaiHumanizedFeatures.map((f) => Math.abs(f.shap_value)), 0.1)
      : 1;

  const buildXaiSummarySentence = () => {
    if (!xaiData || xaiHumanizedFeatures.length === 0) return null;
    const diff = +(xaiData.predicted_value - xaiData.base_value).toFixed(2);
    const directionWord =
      Math.abs(diff) < 0.5
        ? 'utrzyma się blisko typowej średniej'
        : diff > 0
        ? `będzie wyższe od typowej średniej o +${diff} µg/m³`
        : `będzie niższe od typowej średniej o ${Math.abs(diff)} µg/m³`;

    const top1 = xaiHumanizedFeatures[0];
    const top2 = xaiHumanizedFeatures[1];
    return (
      <span>
        Model przewiduje, że za godzinę stężenie <strong>{xaiData.target_pollutant}</strong> wyniesie{' '}
        <strong style={{ color: '#38bdf8' }}>{xaiData.predicted_value} µg/m³</strong> ({directionWord}{' '}
        {xaiData.base_value} µg/m³). Największy wpływ ma na to{' '}
        <strong style={{ color: '#f8fafc' }}>{top1.human.title.toLowerCase()}</strong>
        {top2 ? (
          <>
            {' '}
            oraz <strong style={{ color: '#f8fafc' }}>{top2.human.title.toLowerCase()}</strong>
          </>
        ) : null}
        .
      </span>
    );
  };

  return (
    <div
      style={{
        backgroundColor: '#0f172a',
        color: '#f8fafc',
        minHeight: '100vh',
        padding: '28px 32px',
        fontFamily: 'system-ui, -apple-system, sans-serif',
      }}
    >
      {/* Nagłówek */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          justifyContent: 'space-between',
          alignItems: 'center',
          gap: '16px',
          marginBottom: '26px',
        }}
      >
        <div>
          <h1 style={{ fontSize: '25px', fontWeight: 'bold', margin: '0 0 6px 0' }}>
            System Monitorowania i Prognozowania Jakości Powietrza
          </h1>
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', color: '#94a3b8', gap: '8px', fontSize: '14px' }}>
            <MapPin size={16} color="#3b82f6" />
            <span>Stacja Referencyjna GIOŚ: Łomża, ul. Sikorskiego (ID: 618)</span>
            {latest?.timestamp && <span>| Ostatni odczyt: {latest.timestamp}</span>}
          </div>
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '10px' }}>
          <button
            onClick={() => setHelpModalTab('norms')}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
              padding: '8px 14px',
              backgroundColor: '#1e293b',
              color: '#38bdf8',
              borderRadius: '8px',
              border: '1px solid #334155',
              cursor: 'pointer',
              fontSize: '13px',
              fontWeight: '600',
            }}
          >
            <HelpCircle size={16} />
            <span>Normy GIOŚ i Słownik AI</span>
          </button>

          <button
            onClick={fetchDashboardData}
            disabled={loading}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
              padding: '8px 14px',
              backgroundColor: '#1e293b',
              color: '#e2e8f0',
              borderRadius: '8px',
              border: '1px solid #334155',
              cursor: 'pointer',
              fontSize: '13px',
            }}
          >
            <RefreshCw size={15} />
            <span>{loading ? 'Ładowanie...' : 'Odśwież'}</span>
          </button>

          <div
            style={{
              padding: '8px 14px',
              backgroundColor: '#1e293b',
              borderRadius: '8px',
              border: '1px solid #334155',
              fontSize: '13px',
            }}
          >
            <span style={{ color: isSystemHealthy ? '#10b981' : '#ef4444', fontWeight: 'bold' }}>
              ● {isSystemHealthy ? 'System Aktywny' : 'Brak połączenia'}
            </span>
          </div>
        </div>
      </div>

      {/* Komunikat błędu */}
      {error && (
        <div
          style={{
            backgroundColor: '#450a0a',
            border: '1px solid #dc2626',
            color: '#fecaca',
            padding: '14px 18px',
            borderRadius: '10px',
            marginBottom: '24px',
            display: 'flex',
            alignItems: 'center',
            gap: '10px',
          }}
        >
          <AlertTriangle size={20} />
          <span>{error} Upewnij się, że serwer Uvicorn działa pod adresem {API_BASE_URL}.</span>
        </div>
      )}

      {/* Karty KPI z porównaniem do norm dopuszczalnych GIOŚ */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
          gap: '18px',
          marginBottom: '20px',
        }}
      >
        <PollutantKpiCard
          title="Bieżące PM10"
          value={latest?.pm10}
          unit="µg/m³"
          aqi={pm10Aqi}
          permissibleLimit={GIOS_STANDARDS.pm10.permissibleValue}
          limitDescription="normy dobowej (50 µg/m³)"
        />
        <PollutantKpiCard
          title="Bieżące NO2"
          value={latest?.no2}
          unit="µg/m³"
          aqi={no2Aqi}
          permissibleLimit={GIOS_STANDARDS.no2.permissibleValue}
          limitDescription="normy 1-godz. (200 µg/m³)"
        />
        <KpiCard
          title="Temperatura i Wilgotność"
          value={latest?.temperature !== undefined ? `${latest.temperature}°C` : '--'}
          icon={<Thermometer size={22} color="#3b82f6" />}
          status={`Wilgotność względna: ${latest?.humidity ?? '--'}%`}
        />
        <KpiCard
          title="Wiatr (Wektory Wx, Wy)"
          value={latest?.wind_speed !== undefined ? `${latest.wind_speed} km/h` : '--'}
          icon={<Wind size={22} color="#a855f7" />}
          status={`Wx: ${latest?.wind_x ?? '--'} | Wy: ${latest?.wind_y ?? '--'}`}
        />
        <KpiCard
          title="Ciśnienie atmosferyczne"
          value={latest?.pressure !== undefined ? `${latest.pressure} hPa` : '--'}
          icon={<Gauge size={22} color="#06b6d4" />}
          status="Open-Meteo API"
        />
      </div>

      {/* Pasek skali Polskiego Indeksu Jakości Powietrza GIOŚ */}
      <div
        style={{
          backgroundColor: '#1e293b',
          padding: '16px 20px',
          borderRadius: '12px',
          border: '1px solid #334155',
          marginBottom: '26px',
        }}
      >
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            justifyContent: 'space-between',
            alignItems: 'center',
            gap: '8px',
            marginBottom: '12px',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: '14px', fontWeight: '600' }}>
            <ShieldCheck size={18} color="#10b981" />
            <span>Polski Indeks Jakości Powietrza GIOŚ dla {activeStandard.name} (µg/m³)</span>
          </div>
          <span style={{ fontSize: '13px', color: '#94a3b8' }}>{activeStandard.permissibleLabel}</span>
        </div>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(130px, 1fr))',
            gap: '8px',
          }}
        >
          {activeStandard.levels.map((lvl) => {
            const isCurrent = activeAqi.label === lvl.label;
            return (
              <div
                key={lvl.label}
                style={{
                  backgroundColor: '#0f172a',
                  borderRadius: '8px',
                  padding: '8px 10px',
                  border: isCurrent ? `2px solid ${lvl.color}` : '1px solid #334155',
                  opacity: activeCurrentValue !== undefined && !isCurrent ? 0.72 : 1,
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: '6px', marginBottom: '3px' }}>
                  <span
                    style={{
                      width: '10px',
                      height: '10px',
                      borderRadius: '50%',
                      backgroundColor: lvl.color,
                      display: 'inline-block',
                    }}
                  />
                  <span style={{ fontSize: '12px', fontWeight: '700', color: '#f8fafc' }}>{lvl.label}</span>
                </div>
                <div style={{ fontSize: '11px', color: '#94a3b8' }}>
                  {lvl.range} µg/m³ {isCurrent ? '← Teraz' : ''}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Pasek sterowania wykresem */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          justifyContent: 'space-between',
          alignItems: 'center',
          gap: '16px',
          marginBottom: '14px',
        }}
      >
        <div style={{ display: 'flex', gap: '8px' }}>
          <ToggleButton
            active={selectedParam === 'pm10'}
            onClick={() => setSelectedParam('pm10')}
            label="Pył zawieszony PM10"
          />
          <ToggleButton
            active={selectedParam === 'no2'}
            onClick={() => setSelectedParam('no2')}
            label="Dwutlenek azotu NO2"
          />
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span style={{ color: '#94a3b8', fontSize: '14px' }}>Model predykcyjny:</span>
          <ToggleButton
            active={selectedModel === 'xgb'}
            onClick={() => setSelectedModel('xgb')}
            label="XGBoost Regressor"
          />
          <ToggleButton
            active={selectedModel === 'lstm'}
            onClick={() => setSelectedModel('lstm')}
            label="PyTorch LSTM"
          />
        </div>
      </div>

      {/* Główny wykres z predykcją */}
      <div
        style={{
          backgroundColor: '#1e293b',
          padding: '24px',
          borderRadius: '12px',
          border: '1px solid #334155',
          marginBottom: '26px',
        }}
      >
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            justifyContent: 'space-between',
            alignItems: 'center',
            marginBottom: '18px',
            gap: '12px',
          }}
        >
          <h2 style={{ fontSize: '18px', margin: 0, fontWeight: '600' }}>
            Prognoza stężenia {selectedParam.toUpperCase()} (Ostatnie 24h + Predykcja 12h)
          </h2>

          {currentParamMetrics && (
            <div
              style={{
                display: 'flex',
                flexWrap: 'wrap',
                alignItems: 'center',
                gap: '10px',
                fontSize: '13px',
                color: '#94a3b8',
                backgroundColor: '#0f172a',
                padding: '7px 12px',
                borderRadius: '8px',
                border: '1px solid #334155',
              }}
            >
              <span>Metryki ({selectedModel.toUpperCase()}):</span>
              <strong
                title="Średni błąd bezwzględny (Mean Absolute Error) — im mniej, tym dokładniejsza prognoza"
                style={{ color: '#f8fafc', cursor: 'help' }}
              >
                MAE = {selectedModel === 'xgb' ? currentParamMetrics.XGB_MAE : currentParamMetrics.LSTM_MAE} µg/m³
              </strong>
              <span>|</span>
              <strong
                title="Pierwiastek błędu średniokwadratowego — silniej uwzględnia większe odchyłki w szczytach"
                style={{ color: '#f8fafc', cursor: 'help' }}
              >
                RMSE = {selectedModel === 'xgb' ? currentParamMetrics.XGB_RMSE : currentParamMetrics.LSTM_RMSE}
              </strong>
              <span>|</span>
              <strong
                title="Współczynnik determinacji (0–1) — określa, jaką część zmienności wyjaśnia model"
                style={{ color: '#38bdf8', cursor: 'help' }}
              >
                R² = {selectedModel === 'xgb' ? currentParamMetrics.XGB_R2 : currentParamMetrics.LSTM_R2}
              </strong>
              <button
                onClick={() => setHelpModalTab('metrics')}
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '4px',
                  marginLeft: '4px',
                  padding: '3px 8px',
                  borderRadius: '6px',
                  border: '1px solid #3b82f6',
                  backgroundColor: 'rgba(59, 130, 246, 0.15)',
                  color: '#60a5fa',
                  fontSize: '12px',
                  fontWeight: '600',
                  cursor: 'pointer',
                }}
              >
                <HelpCircle size={13} />
                <span>Co to znaczy?</span>
              </button>
            </div>
          )}
        </div>

        <div style={{ height: '380px', width: '100%' }}>
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={{ top: 14, right: 20, bottom: 5, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" vertical={false} />
              <XAxis dataKey="time" stroke="#94a3b8" />
              <YAxis
                stroke="#94a3b8"
                unit=" µg"
                domain={
                  selectedParam === 'pm10'
                    ? [0, (dataMax) => Math.max(58, Math.ceil((dataMax || 50) * 1.15))]
                    : [0, 'auto']
                }
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0f172a',
                  border: '1px solid #334155',
                  borderRadius: '8px',
                }}
                labelFormatter={(label, payload) => payload?.[0]?.payload?.fullTimestamp || label}
              />
              <Legend verticalAlign="top" height={36} />
              {lastHistoryTime && (
                <ReferenceLine
                  x={lastHistoryTime}
                  stroke="#64748b"
                  strokeDasharray="3 3"
                  label={{ position: 'top', value: 'Teraz', fill: '#94a3b8', fontSize: 12 }}
                />
              )}
              {selectedParam === 'pm10' && (
                <ReferenceLine
                  y={50}
                  stroke="#f59e0b"
                  strokeDasharray="6 4"
                  label={{
                    position: 'insideTopLeft',
                    value: 'Poziom dopuszczalny dobowy (50 µg/m³)',
                    fill: '#fbbf24',
                    fontSize: 12,
                  }}
                />
              )}
              <Line
                type="monotone"
                name={`Pomiar rzeczywisty GIOŚ (${selectedParam.toUpperCase()})`}
                dataKey="historyVal"
                stroke="#3b82f6"
                strokeWidth={3}
                dot={{ r: 3 }}
                connectNulls={false}
              />
              <Line
                type="monotone"
                name={`Predykcja AI (${selectedModel === 'xgb' ? 'XGBoost' : 'LSTM'})`}
                dataKey="predVal"
                stroke="#ef4444"
                strokeWidth={3}
                strokeDasharray="5 5"
                dot={{ r: 4 }}
                connectNulls={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Sekcja Explainable AI (SHAP) w przystępnym języku */}
      {xaiData && (
        <div
          style={{
            backgroundColor: '#1e293b',
            padding: '24px',
            borderRadius: '12px',
            border: '1px solid #334155',
          }}
        >
          <div
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              justifyContent: 'space-between',
              alignItems: 'center',
              gap: '12px',
              marginBottom: '14px',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <BrainCircuit size={22} color="#38bdf8" />
              <h2 style={{ fontSize: '18px', margin: 0, fontWeight: '600' }}>
                Dlaczego model przewiduje taki wynik? (Wyjaśnienie prognozy na najbliższą godzinę)
              </h2>
            </div>

            <button
              onClick={() => setShowTechnicalXai((prev) => !prev)}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '6px',
                padding: '6px 12px',
                borderRadius: '8px',
                border: '1px solid #334155',
                backgroundColor: showTechnicalXai ? '#1d4ed8' : '#0f172a',
                color: '#cbd5e1',
                fontSize: '12px',
                cursor: 'pointer',
              }}
            >
              <Code2 size={14} />
              <span>{showTechnicalXai ? 'Ukryj nazwy techniczne' : 'Pokaż nazwy techniczne (SHAP)'}</span>
            </button>
          </div>

          {/* Podsumowanie jednym zdaniem po polsku */}
          <div
            style={{
              backgroundColor: '#0f172a',
              borderLeft: '4px solid #38bdf8',
              padding: '14px 16px',
              borderRadius: '8px',
              marginBottom: '20px',
              fontSize: '14px',
              lineHeight: '1.6',
              color: '#e2e8f0',
            }}
          >
            {buildXaiSummarySentence()}
          </div>

          {/* Karty poszczególnych czynników */}
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))',
              gap: '14px',
            }}
          >
            {xaiHumanizedFeatures.map((feat) => {
              const isPositive = feat.shap_value > 0;
              const barPercent = Math.min(100, Math.round((Math.abs(feat.shap_value) / maxAbsShap) * 100));

              return (
                <div
                  key={feat.feature}
                  style={{
                    backgroundColor: '#0f172a',
                    padding: '16px',
                    borderRadius: '10px',
                    border: '1px solid #334155',
                    display: 'flex',
                    flexDirection: 'column',
                    justifyContent: 'space-between',
                    gap: '10px',
                  }}
                >
                  <div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: '8px' }}>
                      <span style={{ fontWeight: '600', fontSize: '14px', color: '#f8fafc' }}>
                        {feat.human.title}
                      </span>
                      <span
                        style={{
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: '2px',
                          fontWeight: '700',
                          fontSize: '12px',
                          padding: '3px 8px',
                          borderRadius: '6px',
                          whiteSpace: 'nowrap',
                          backgroundColor: isPositive ? 'rgba(239, 68, 68, 0.15)' : 'rgba(16, 185, 129, 0.15)',
                          color: isPositive ? '#f87171' : '#34d399',
                        }}
                      >
                        {isPositive ? <ArrowUpRight size={14} /> : <ArrowDownRight size={14} />}
                        {isPositive ? `+${feat.shap_value}` : feat.shap_value} µg/m³
                      </span>
                    </div>

                    <div style={{ fontSize: '13px', color: '#94a3b8', marginTop: '6px', lineHeight: '1.45' }}>
                      {feat.human.description}
                    </div>

                    {showTechnicalXai && (
                      <div style={{ fontSize: '11px', color: '#64748b', marginTop: '6px', fontFamily: 'monospace' }}>
                        Cecha modelu: {feat.feature} = {feat.actual_value}
                      </div>
                    )}
                  </div>

                  {/* Pasek siły wpływu czynnika */}
                  <div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', color: '#64748b', marginBottom: '4px' }}>
                      <span>{isPositive ? 'Podnosi prognozę' : 'Obniża prognozę'}</span>
                      <span>Siła wpływu: {barPercent}%</span>
                    </div>
                    <div style={{ height: '6px', backgroundColor: '#1e293b', borderRadius: '999px', overflow: 'hidden' }}>
                      <div
                        style={{
                          width: `${barPercent}%`,
                          height: '100%',
                          backgroundColor: isPositive ? '#ef4444' : '#10b981',
                          borderRadius: '999px',
                        }}
                      />
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Okno pomocy (Modal): Wyjaśnienie metryk AI oraz norm GIOŚ */}
      {helpModalTab && (
        <div
          onClick={() => setHelpModalTab(null)}
          style={{
            position: 'fixed',
            inset: 0,
            backgroundColor: 'rgba(2, 6, 23, 0.78)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            padding: '20px',
            zIndex: 50,
          }}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            style={{
              backgroundColor: '#1e293b',
              border: '1px solid #475569',
              borderRadius: '14px',
              maxWidth: '720px',
              width: '100%',
              maxHeight: '88vh',
              overflowY: 'auto',
              padding: '24px',
              boxShadow: '0 25px 50px -12px rgba(0, 0, 0, 0.6)',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '18px' }}>
              <h2 style={{ margin: 0, fontSize: '20px', fontWeight: '700' }}>
                Przewodnik po systemie: Metryki AI i Normy GIOŚ
              </h2>
              <button
                onClick={() => setHelpModalTab(null)}
                style={{
                  background: 'transparent',
                  border: 'none',
                  color: '#94a3b8',
                  cursor: 'pointer',
                  padding: '4px',
                }}
              >
                <X size={22} />
              </button>
            </div>

            {/* Zakładki wewnątrz okna pomocy */}
            <div style={{ display: 'flex', gap: '8px', marginBottom: '20px' }}>
              <ToggleButton
                active={helpModalTab === 'metrics'}
                onClick={() => setHelpModalTab('metrics')}
                label="Jak czytać metryki (MAE, RMSE, R²)?"
              />
              <ToggleButton
                active={helpModalTab === 'norms'}
                onClick={() => setHelpModalTab('norms')}
                label="Normy dopuszczalne i skala GIOŚ"
              />
            </div>

            {helpModalTab === 'metrics' ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '14px', fontSize: '14px', lineHeight: '1.6' }}>
                <p style={{ color: '#cbd5e1', margin: 0 }}>
                  Metryki widoczne nad wykresem pokazują, jak dokładnie dany model sztucznej inteligencji przewidywał
                  jakość powietrza w Łomży na niezależnym zbiorze testowym (ponad 2 000 godzin pomiarów, których model nie
                  widział podczas nauki):
                </p>

                <div style={{ backgroundColor: '#0f172a', padding: '14px 16px', borderRadius: '10px', border: '1px solid #334155' }}>
                  <div style={{ fontWeight: '700', color: '#38bdf8', marginBottom: '4px' }}>
                    1. MAE — Średni błąd bezwzględny (Mean Absolute Error)
                  </div>
                  <div style={{ color: '#cbd5e1' }}>
                    Mówi wprost, o ile średnio w <strong>µg/m³</strong> myli się prognoza względem rzeczywistego odczytu
                    stacji GIOŚ. Przykładowo wartość <strong>MAE = 2,0 µg/m³</strong> oznacza, że gdy w powietrzu jest
                    25 µg/m³, model typowo wskazuje wynik między 23 a 27 µg/m³. <strong>Im bliżej 0, tym lepiej.</strong>
                  </div>
                </div>

                <div style={{ backgroundColor: '#0f172a', padding: '14px 16px', borderRadius: '10px', border: '1px solid #334155' }}>
                  <div style={{ fontWeight: '700', color: '#38bdf8', marginBottom: '4px' }}>
                    2. RMSE — Pierwiastek błędu średniokwadratowego
                  </div>
                  <div style={{ color: '#cbd5e1' }}>
                    Działa podobnie do MAE, ale <strong>znacznie mocniej karze duże pojedyncze pomyłki</strong> (np. podczas
                    nagłych zimowych skoków smogu). Jeśli RMSE jest wyższe niż MAE, oznacza to, że poza typowymi godzinami
                    zdarzają się pojedyncze gwałtowne piki trudniejsze do przewidzenia. <strong>Im bliżej 0, tym lepiej.</strong>
                  </div>
                </div>

                <div style={{ backgroundColor: '#0f172a', padding: '14px 16px', borderRadius: '10px', border: '1px solid #334155' }}>
                  <div style={{ fontWeight: '700', color: '#38bdf8', marginBottom: '4px' }}>
                    3. R² — Współczynnik determinacji (dopasowanie modelu)
                  </div>
                  <div style={{ color: '#cbd5e1' }}>
                    Określa w skali od 0 do 1 (czyli od 0% do 100%), jaką część zmienności stężenia zanieczyszczeń model
                    potrafi wyjaśnić na podstawie pogody i ostatnich godzin. Przykładowo <strong>R² = 0,823</strong> oznacza,
                    że model wyjaśnia <strong>82,3%</strong> zmian poziomu zanieczyszczeń w Łomży. <strong>Im bliżej 1,0, tym lepiej.</strong>
                  </div>
                </div>
              </div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '16px', fontSize: '14px', lineHeight: '1.6' }}>
                <div style={{ backgroundColor: '#0f172a', padding: '14px 16px', borderRadius: '10px', border: '1px solid #334155' }}>
                  <div style={{ fontWeight: '700', color: '#fbbf24', marginBottom: '6px' }}>
                    Ustawowe normy jakości powietrza w Polsce (Rozporządzenie MKiŚ)
                  </div>
                  <ul style={{ margin: 0, paddingLeft: '20px', color: '#cbd5e1' }}>
                    <li>
                      <strong>Pył zawieszony PM10:</strong> poziom dopuszczalny (średnia dobowa 24h) wynosi{' '}
                      <strong>50 µg/m³</strong>, poziom informowania to <strong>100 µg/m³</strong>, a poziom alarmowy to{' '}
                      <strong>150 µg/m³</strong>.
                    </li>
                    <li>
                      <strong>Dwutlenek azotu NO₂:</strong> poziom dopuszczalny (1-godzinny) wynosi{' '}
                      <strong>200 µg/m³</strong>, a poziom alarmowy to <strong>400 µg/m³</strong> (norma średnioroczna: 40 µg/m³).
                    </li>
                  </ul>
                </div>

                <div style={{ color: '#cbd5e1' }}>
                  <strong>Polski Indeks Jakości Powietrza GIOŚ</strong> klasyfikuje bieżące odczyty godzinowe w 6-stopniowej
                  skali od <em>Bardzo dobrego</em> (zielony — brak zagrożenia dla zdrowia) po <em>Bardzo zły</em> (ciemnoczerwony —
                  zalecane ograniczenie aktywności na zewnątrz).
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

function ToggleButton({ active, onClick, label }) {
  return (
    <button
      onClick={onClick}
      style={{
        padding: '8px 14px',
        borderRadius: '8px',
        border: active ? '1px solid #3b82f6' : '1px solid #334155',
        backgroundColor: active ? '#1d4ed8' : '#1e293b',
        color: '#f8fafc',
        fontWeight: active ? '600' : '400',
        fontSize: '13px',
        cursor: 'pointer',
      }}
    >
      {label}
    </button>
  );
}

function PollutantKpiCard({ title, value, unit, aqi, permissibleLimit, limitDescription }) {
  const hasValue = value !== null && value !== undefined;
  const percentOfLimit = hasValue ? Math.round((value / permissibleLimit) * 100) : 0;
  const barWidth = Math.min(100, percentOfLimit);

  return (
    <div style={{ backgroundColor: '#1e293b', padding: '20px', borderRadius: '12px', border: '1px solid #334155' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '12px' }}>
        <span style={{ color: '#94a3b8', fontSize: '14px', fontWeight: '500' }}>{title}</span>
        <Activity size={22} color={aqi.color} />
      </div>

      <div style={{ fontSize: '24px', fontWeight: 'bold', marginBottom: '6px' }}>
        {hasValue ? `${value} ${unit}` : 'Brak'}
      </div>

      <div style={{ fontSize: '12px', color: aqi.color, fontWeight: '700', marginBottom: '10px' }}>
        Indeks GIOŚ: {aqi.label}
      </div>

      {/* Pasek porównania do ustawowego poziomu dopuszczalnego */}
      <div>
        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', color: '#94a3b8', marginBottom: '4px' }}>
          <span>{hasValue ? `${percentOfLimit}% ${limitDescription}` : limitDescription}</span>
        </div>
        <div style={{ height: '6px', backgroundColor: '#0f172a', borderRadius: '999px', overflow: 'hidden' }}>
          <div
            style={{
              width: `${barWidth}%`,
              height: '100%',
              backgroundColor: aqi.color,
              borderRadius: '999px',
            }}
          />
        </div>
      </div>
    </div>
  );
}

function KpiCard({ title, value, icon, status }) {
  return (
    <div style={{ backgroundColor: '#1e293b', padding: '20px', borderRadius: '12px', border: '1px solid #334155' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '12px' }}>
        <span style={{ color: '#94a3b8', fontSize: '14px', fontWeight: '500' }}>{title}</span>
        {icon}
      </div>
      <div style={{ fontSize: '24px', fontWeight: 'bold', marginBottom: '8px' }}>{value}</div>
      <div style={{ fontSize: '12px', color: '#94a3b8' }}>{status}</div>
    </div>
  );
}