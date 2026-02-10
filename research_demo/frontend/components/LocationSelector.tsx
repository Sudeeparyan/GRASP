import React, { useState, useEffect } from "react";
import {
  MapPin,
  Globe,
  Building2,
  Map,
  Navigation,
  ChevronRight,
  ChevronDown,
  Car,
  AlertTriangle,
  Users,
  Gauge,
  Layers,
  Check,
  X,
  Info,
} from "lucide-react";
import {
  LOCATIONS,
  getAllCountries,
  getCitiesByCountry,
  getAreasByCity,
  getStreetsByArea,
  getStreetById,
  getLocationPath,
  Country,
  City,
  Area,
  Street,
} from "../data/locations";

export interface SelectedLocation {
  country: Country;
  city: City;
  area: Area;
  street: Street;
  fullPath: string;
}

interface LocationSelectorProps {
  onLocationSelect: (location: SelectedLocation) => void;
  onComparisonModeChange?: (enabled: boolean) => void;
  comparisonMode?: boolean;
  disabled?: boolean;
}

const LocationSelector: React.FC<LocationSelectorProps> = ({
  onLocationSelect,
  onComparisonModeChange,
  comparisonMode = false,
  disabled = false,
}) => {
  const [selectedCountry, setSelectedCountry] = useState<string>("");
  const [selectedCity, setSelectedCity] = useState<string>("");
  const [selectedArea, setSelectedArea] = useState<string>("");
  const [selectedStreet, setSelectedStreet] = useState<string>("");
  const [expandedSection, setExpandedSection] = useState<string>("country");

  const countries = getAllCountries();
  const cities = selectedCountry ? getCitiesByCountry(selectedCountry) : [];
  const areas =
    selectedCountry && selectedCity
      ? getAreasByCity(selectedCountry, selectedCity)
      : [];
  const streets =
    selectedCountry && selectedCity && selectedArea
      ? getStreetsByArea(selectedCountry, selectedCity, selectedArea)
      : [];

  // Get full location object when all selections are made
  const currentStreet = selectedStreet
    ? getStreetById(selectedCountry, selectedCity, selectedArea, selectedStreet)
    : null;

  // Reset downstream selections when parent changes
  useEffect(() => {
    setSelectedCity("");
    setSelectedArea("");
    setSelectedStreet("");
  }, [selectedCountry]);

  useEffect(() => {
    setSelectedArea("");
    setSelectedStreet("");
  }, [selectedCity]);

  useEffect(() => {
    setSelectedStreet("");
  }, [selectedArea]);

  // Auto-advance to next section when selection is made
  useEffect(() => {
    if (selectedCountry && !selectedCity) setExpandedSection("city");
  }, [selectedCountry]);

  useEffect(() => {
    if (selectedCity && !selectedArea) setExpandedSection("area");
  }, [selectedCity]);

  useEffect(() => {
    if (selectedArea && !selectedStreet) setExpandedSection("street");
  }, [selectedArea]);

  const handleConfirmSelection = () => {
    if (!selectedCountry || !selectedCity || !selectedArea || !selectedStreet)
      return;

    const country = LOCATIONS.find((c) => c.id === selectedCountry);
    const city = country?.cities.find((c) => c.id === selectedCity);
    const area = city?.areas.find((a) => a.id === selectedArea);
    const street = area?.streets.find((s) => s.id === selectedStreet);

    if (country && city && area && street) {
      onLocationSelect({
        country,
        city,
        area,
        street,
        fullPath: getLocationPath(
          selectedCountry,
          selectedCity,
          selectedArea,
          selectedStreet
        ),
      });
    }
  };

  const getStreetTypeIcon = (type: string) => {
    switch (type) {
      case "intersection":
        return <Layers size={12} className="text-amber-400" />;
      case "highway":
        return <Navigation size={12} className="text-blue-400" />;
      case "t-junction":
        return <Map size={12} className="text-purple-400" />;
      case "roundabout":
        return <Globe size={12} className="text-green-400" />;
      case "merge":
        return <ChevronRight size={12} className="text-cyan-400" />;
      default:
        return <MapPin size={12} />;
    }
  };

  const getTrafficDensityColor = (density: string) => {
    switch (density) {
      case "low":
        return "bg-green-500/20 text-green-400 border-green-500/30";
      case "medium":
        return "bg-amber-500/20 text-amber-400 border-amber-500/30";
      case "high":
        return "bg-red-500/20 text-red-400 border-red-500/30";
      default:
        return "bg-slate-500/20 text-slate-400";
    }
  };

  const SectionHeader: React.FC<{
    title: string;
    icon: React.ReactNode;
    section: string;
    completed: boolean;
    value?: string;
  }> = ({ title, icon, section, completed, value }) => (
    <button
      onClick={() =>
        setExpandedSection(expandedSection === section ? "" : section)
      }
      disabled={disabled}
      className={`w-full flex items-center justify-between p-2 rounded-lg transition-all ${
        expandedSection === section
          ? "bg-indigo-500/20 border-indigo-500/50"
          : completed
          ? "bg-emerald-500/10 border-emerald-500/30"
          : "bg-slate-800/50 border-slate-700"
      } border disabled:opacity-50`}
    >
      <div className="flex items-center gap-2">
        <div
          className={`p-1 rounded ${
            completed
              ? "bg-emerald-500/20 text-emerald-400"
              : "bg-slate-700 text-slate-400"
          }`}
        >
          {icon}
        </div>
        <div className="text-left">
          <div className="text-[10px] uppercase font-bold text-slate-500">
            {title}
          </div>
          {value && (
            <div className="text-xs font-medium text-slate-200 truncate max-w-[150px]">
              {value}
            </div>
          )}
        </div>
      </div>
      <div className="flex items-center gap-1">
        {completed && <Check size={12} className="text-emerald-400" />}
        {expandedSection === section ? (
          <ChevronDown size={14} className="text-slate-400" />
        ) : (
          <ChevronRight size={14} className="text-slate-400" />
        )}
      </div>
    </button>
  );

  return (
    <div className="flex flex-col gap-3">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <div className="p-1.5 bg-gradient-to-br from-indigo-500 to-purple-600 rounded text-white">
            <Globe size={14} />
          </div>
          <span className="text-xs font-bold text-slate-300">
            Real World Location
          </span>
        </div>
      </div>

      {/* Country Selection */}
      <div className="space-y-2">
        <SectionHeader
          title="Country"
          icon={<Globe size={12} />}
          section="country"
          completed={!!selectedCountry}
          value={countries.find((c) => c.id === selectedCountry)?.name}
        />
        {expandedSection === "country" && (
          <div className="grid grid-cols-2 gap-1 pl-2 animate-in fade-in slide-in-from-top-2 duration-200">
            {countries.map((country) => (
              <button
                key={country.id}
                onClick={() => setSelectedCountry(country.id)}
                disabled={disabled}
                className={`p-2 rounded-lg border text-left transition-all ${
                  selectedCountry === country.id
                    ? "bg-indigo-500/20 border-indigo-500/50 text-indigo-300"
                    : "bg-slate-800/50 border-slate-700 text-slate-400 hover:bg-slate-700/50 hover:text-slate-200"
                } disabled:opacity-50`}
              >
                <div className="text-xs font-medium">{country.name}</div>
                <div className="text-[9px] text-slate-500">
                  {country.drivingSide === "left" ? "🚗← Left" : "→🚗 Right"}{" "}
                  side
                </div>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* City Selection */}
      {selectedCountry && (
        <div className="space-y-2">
          <SectionHeader
            title="City"
            icon={<Building2 size={12} />}
            section="city"
            completed={!!selectedCity}
            value={cities.find((c) => c.id === selectedCity)?.name}
          />
          {expandedSection === "city" && (
            <div className="flex flex-col gap-1 pl-2 animate-in fade-in slide-in-from-top-2 duration-200">
              {cities.map((city) => (
                <button
                  key={city.id}
                  onClick={() => setSelectedCity(city.id)}
                  disabled={disabled}
                  className={`p-2 rounded-lg border text-left transition-all ${
                    selectedCity === city.id
                      ? "bg-indigo-500/20 border-indigo-500/50 text-indigo-300"
                      : "bg-slate-800/50 border-slate-700 text-slate-400 hover:bg-slate-700/50 hover:text-slate-200"
                  } disabled:opacity-50`}
                >
                  <div className="text-xs font-medium">{city.name}</div>
                  <div className="text-[9px] text-slate-500 line-clamp-1">
                    {city.description}
                  </div>
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Area Selection */}
      {selectedCity && (
        <div className="space-y-2">
          <SectionHeader
            title="Area"
            icon={<Map size={12} />}
            section="area"
            completed={!!selectedArea}
            value={areas.find((a) => a.id === selectedArea)?.name}
          />
          {expandedSection === "area" && (
            <div className="flex flex-col gap-1 pl-2 animate-in fade-in slide-in-from-top-2 duration-200">
              {areas.map((area) => (
                <button
                  key={area.id}
                  onClick={() => setSelectedArea(area.id)}
                  disabled={disabled}
                  className={`p-2 rounded-lg border text-left transition-all ${
                    selectedArea === area.id
                      ? "bg-indigo-500/20 border-indigo-500/50 text-indigo-300"
                      : "bg-slate-800/50 border-slate-700 text-slate-400 hover:bg-slate-700/50 hover:text-slate-200"
                  } disabled:opacity-50`}
                >
                  <div className="flex items-center justify-between">
                    <div className="text-xs font-medium">{area.name}</div>
                    <div className="text-[9px] text-slate-500">
                      {area.streets.length} locations
                    </div>
                  </div>
                  <div className="text-[9px] text-slate-500 line-clamp-1">
                    {area.description}
                  </div>
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Street/Location Selection */}
      {selectedArea && (
        <div className="space-y-2">
          <SectionHeader
            title="Junction/Road"
            icon={<Navigation size={12} />}
            section="street"
            completed={!!selectedStreet}
            value={streets.find((s) => s.id === selectedStreet)?.name}
          />
          {expandedSection === "street" && (
            <div className="flex flex-col gap-1 pl-2 animate-in fade-in slide-in-from-top-2 duration-200 max-h-[200px] overflow-y-auto custom-scrollbar">
              {streets.map((street) => (
                <button
                  key={street.id}
                  onClick={() => setSelectedStreet(street.id)}
                  disabled={disabled}
                  className={`p-2 rounded-lg border text-left transition-all ${
                    selectedStreet === street.id
                      ? "bg-indigo-500/20 border-indigo-500/50"
                      : "bg-slate-800/50 border-slate-700 hover:bg-slate-700/50"
                  } disabled:opacity-50`}
                >
                  <div className="flex items-center justify-between mb-1">
                    <div className="flex items-center gap-1.5">
                      {getStreetTypeIcon(street.type)}
                      <span className="text-xs font-medium text-slate-200">
                        {street.name}
                      </span>
                    </div>
                    <span
                      className={`text-[8px] px-1.5 py-0.5 rounded border ${getTrafficDensityColor(
                        street.trafficDensity
                      )}`}
                    >
                      {street.trafficDensity.toUpperCase()}
                    </span>
                  </div>
                  <div className="text-[9px] text-slate-500 line-clamp-1 mb-1.5">
                    {street.description}
                  </div>
                  <div className="flex flex-wrap gap-1">
                    <span className="text-[8px] px-1.5 py-0.5 bg-slate-700 rounded text-slate-400">
                      <Gauge size={8} className="inline mr-0.5" />
                      {street.speedLimit} km/h
                    </span>
                    <span className="text-[8px] px-1.5 py-0.5 bg-slate-700 rounded text-slate-400">
                      <Car size={8} className="inline mr-0.5" />
                      {street.lanes} lanes
                    </span>
                    {street.hasPedestrians && (
                      <span className="text-[8px] px-1.5 py-0.5 bg-amber-500/20 rounded text-amber-400">
                        <Users size={8} className="inline mr-0.5" />
                        Pedestrians
                      </span>
                    )}
                  </div>
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Selected Location Summary */}
      {currentStreet && (
        <div className="p-2 bg-gradient-to-r from-indigo-500/10 to-purple-500/10 border border-indigo-500/30 rounded-lg animate-in fade-in slide-in-from-bottom-2 duration-200">
          <div className="flex items-start gap-2">
            <Info size={14} className="text-indigo-400 mt-0.5 shrink-0" />
            <div className="flex-1 min-w-0">
              <div className="text-[10px] font-bold text-indigo-300 mb-1">
                SELECTED LOCATION
              </div>
              <div className="text-[9px] text-slate-300 mb-2">
                {getLocationPath(
                  selectedCountry,
                  selectedCity,
                  selectedArea,
                  selectedStreet
                )}
              </div>
              {currentStreet.specialFeatures &&
                currentStreet.specialFeatures.length > 0 && (
                  <div className="flex flex-wrap gap-1">
                    {currentStreet.specialFeatures.map((feature, idx) => (
                      <span
                        key={idx}
                        className="text-[8px] px-1.5 py-0.5 bg-purple-500/20 border border-purple-500/30 rounded text-purple-300"
                      >
                        {feature}
                      </span>
                    ))}
                  </div>
                )}
            </div>
          </div>
        </div>
      )}

      {/* Comparison Mode Toggle */}
      {onComparisonModeChange && (
        <div
          className={`p-2 rounded-lg border transition-all cursor-pointer ${
            comparisonMode
              ? "bg-orange-500/20 border-orange-500/50"
              : "bg-slate-800/50 border-slate-700 hover:bg-slate-700/50"
          }`}
          onClick={() => !disabled && onComparisonModeChange(!comparisonMode)}
        >
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <AlertTriangle
                size={14}
                className={
                  comparisonMode ? "text-orange-400" : "text-slate-500"
                }
              />
              <div>
                <div className="text-xs font-medium text-slate-200">
                  AI vs Non-AI Comparison
                </div>
                <div className="text-[9px] text-slate-500">
                  See collision difference with/without AI
                </div>
              </div>
            </div>
            <div
              className={`w-8 h-4 rounded-full p-0.5 transition-all ${
                comparisonMode ? "bg-orange-500" : "bg-slate-600"
              }`}
            >
              <div
                className={`w-3 h-3 rounded-full bg-white transition-all ${
                  comparisonMode ? "translate-x-4" : "translate-x-0"
                }`}
              />
            </div>
          </div>
        </div>
      )}

      {/* Confirm Button */}
      <button
        onClick={handleConfirmSelection}
        disabled={!selectedStreet || disabled}
        className="w-full py-2.5 bg-gradient-to-r from-indigo-600 to-purple-600 hover:from-indigo-500 hover:to-purple-500 text-white rounded-xl text-sm font-semibold transition-all shadow-lg shadow-indigo-500/20 active:scale-[0.98] disabled:opacity-50 disabled:grayscale disabled:cursor-not-allowed flex items-center justify-center gap-2"
      >
        <Navigation size={16} />
        Load Simulation
      </button>
    </div>
  );
};

export default LocationSelector;
