// Real-world location data for autonomous vehicle simulation
// Hierarchical: Country -> City -> Area -> Street/Junction

export interface Street {
  id: string;
  name: string;
  type: 'intersection' | 'highway' | 't-junction' | 'roundabout' | 'merge';
  description: string;
  coordinates: { lat: number; lng: number };
  speedLimit: number; // km/h
  lanes: number;
  hasPedestrians: boolean;
  trafficDensity: 'low' | 'medium' | 'high';
  specialFeatures?: string[];
}

export interface Area {
  id: string;
  name: string;
  description: string;
  streets: Street[];
}

export interface City {
  id: string;
  name: string;
  country: string;
  timezone: string;
  description: string;
  areas: Area[];
}

export interface Country {
  id: string;
  name: string;
  code: string;
  drivingSide: 'left' | 'right';
  cities: City[];
}

// ============================================================================
// LOCATION DATABASE
// ============================================================================

export const LOCATIONS: Country[] = [
  // =========================================================================
  // IRELAND
  // =========================================================================
  {
    id: 'ireland',
    name: 'Ireland',
    code: 'IE',
    drivingSide: 'left',
    cities: [
      {
        id: 'dublin',
        name: 'Dublin',
        country: 'Ireland',
        timezone: 'Europe/Dublin',
        description: 'Capital city of Ireland with mixed road infrastructure',
        areas: [
          {
            id: 'city-centre',
            name: 'City Centre',
            description: 'Historic city centre with busy intersections',
            streets: [
              {
                id: 'oconnell-street',
                name: "O'Connell Street",
                type: 'intersection',
                description: "Dublin's main thoroughfare - major intersection at O'Connell Bridge",
                coordinates: { lat: 53.3498, lng: -6.2603 },
                speedLimit: 30,
                lanes: 4,
                hasPedestrians: true,
                trafficDensity: 'high',
                specialFeatures: ['Luas tram crossing', 'Heavy pedestrian area', 'Bus lanes']
              },
              {
                id: 'college-green',
                name: 'College Green',
                type: 'intersection',
                description: 'Historic junction near Trinity College - complex multi-lane intersection',
                coordinates: { lat: 53.3442, lng: -6.2594 },
                speedLimit: 30,
                lanes: 3,
                hasPedestrians: true,
                trafficDensity: 'high',
                specialFeatures: ['Luas crossing', 'Cyclist priority', 'Bus terminus']
              },
              {
                id: 'stephens-green',
                name: "St. Stephen's Green",
                type: 'roundabout',
                description: 'Roundabout system around the famous park',
                coordinates: { lat: 53.3382, lng: -6.2591 },
                speedLimit: 30,
                lanes: 2,
                hasPedestrians: true,
                trafficDensity: 'medium',
                specialFeatures: ['Park entrance crossings', 'Shopping area']
              }
            ]
          },
          {
            id: 'docklands',
            name: 'Dublin Docklands',
            description: 'Modern business district with newer road infrastructure',
            streets: [
              {
                id: 'grand-canal-dock',
                name: 'Grand Canal Dock',
                type: 'intersection',
                description: 'Modern intersection in tech hub area',
                coordinates: { lat: 53.3398, lng: -6.2382 },
                speedLimit: 50,
                lanes: 2,
                hasPedestrians: true,
                trafficDensity: 'medium',
                specialFeatures: ['Tech company offices', 'Modern infrastructure']
              },
              {
                id: 'east-link-bridge',
                name: 'East Link Bridge',
                type: 'merge',
                description: 'Bridge merge point connecting north and south docklands',
                coordinates: { lat: 53.3456, lng: -6.2289 },
                speedLimit: 50,
                lanes: 2,
                hasPedestrians: false,
                trafficDensity: 'medium',
                specialFeatures: ['Toll bridge', 'Bridge merge']
              }
            ]
          },
          {
            id: 'm50-motorway',
            name: 'M50 Motorway',
            description: 'Dublin orbital motorway - high-speed multi-lane highway',
            streets: [
              {
                id: 'm50-junction-7',
                name: 'M50 Junction 7 (Lucan)',
                type: 'merge',
                description: 'Major motorway merge point at Lucan interchange',
                coordinates: { lat: 53.3555, lng: -6.4298 },
                speedLimit: 120,
                lanes: 4,
                hasPedestrians: false,
                trafficDensity: 'high',
                specialFeatures: ['High-speed merge', 'Toll plaza nearby']
              },
              {
                id: 'm50-junction-9',
                name: 'M50 Junction 9 (Red Cow)',
                type: 'merge',
                description: 'Complex interchange with multiple merge points',
                coordinates: { lat: 53.3177, lng: -6.3772 },
                speedLimit: 100,
                lanes: 5,
                hasPedestrians: false,
                trafficDensity: 'high',
                specialFeatures: ['Luas interchange', 'Multiple ramps']
              },
              {
                id: 'm50-highway',
                name: 'M50 Motorway Section',
                type: 'highway',
                description: 'Standard motorway section for high-speed autonomous testing',
                coordinates: { lat: 53.3400, lng: -6.4000 },
                speedLimit: 120,
                lanes: 4,
                hasPedestrians: false,
                trafficDensity: 'medium',
                specialFeatures: ['Emergency lanes', 'Speed cameras']
              }
            ]
          },
          {
            id: 'sandyford',
            name: 'Sandyford Business District',
            description: 'Suburban business park with modern roads',
            streets: [
              {
                id: 'sandyford-industrial',
                name: 'Sandyford Industrial Estate',
                type: 't-junction',
                description: 'T-junction with warehouse traffic',
                coordinates: { lat: 53.2773, lng: -6.2204 },
                speedLimit: 50,
                lanes: 2,
                hasPedestrians: false,
                trafficDensity: 'low',
                specialFeatures: ['Heavy vehicle traffic', 'Industrial area']
              },
              {
                id: 'beacon-court',
                name: 'Beacon Court',
                type: 'roundabout',
                description: 'Modern roundabout near shopping centre',
                coordinates: { lat: 53.2692, lng: -6.2167 },
                speedLimit: 50,
                lanes: 2,
                hasPedestrians: true,
                trafficDensity: 'medium',
                specialFeatures: ['Shopping centre access', 'Luas nearby']
              }
            ]
          }
        ]
      },
      {
        id: 'cork',
        name: 'Cork',
        country: 'Ireland',
        timezone: 'Europe/Dublin',
        description: 'Second largest city with river crossings and hills',
        areas: [
          {
            id: 'cork-city-centre',
            name: 'Cork City Centre',
            description: 'Island city centre with bridges',
            streets: [
              {
                id: 'patrick-street',
                name: "St. Patrick's Street",
                type: 'intersection',
                description: 'Main shopping street - curved road design',
                coordinates: { lat: 51.8985, lng: -8.4756 },
                speedLimit: 30,
                lanes: 2,
                hasPedestrians: true,
                trafficDensity: 'high',
                specialFeatures: ['Curved road', 'Bus priority']
              },
              {
                id: 'brian-boru-bridge',
                name: 'Brian Boru Bridge',
                type: 'merge',
                description: 'River crossing with merge traffic',
                coordinates: { lat: 51.9011, lng: -8.4653 },
                speedLimit: 50,
                lanes: 2,
                hasPedestrians: true,
                trafficDensity: 'medium',
                specialFeatures: ['River crossing', 'Rail station nearby']
              }
            ]
          },
          {
            id: 'n40-ring-road',
            name: 'N40 South Ring Road',
            description: 'Cork orbital road',
            streets: [
              {
                id: 'n40-kinsale-junction',
                name: 'N40 Kinsale Road Junction',
                type: 'merge',
                description: 'Major interchange point',
                coordinates: { lat: 51.8769, lng: -8.4691 },
                speedLimit: 100,
                lanes: 3,
                hasPedestrians: false,
                trafficDensity: 'medium',
                specialFeatures: ['High-speed merge', 'Multiple exits']
              }
            ]
          }
        ]
      },
      {
        id: 'galway',
        name: 'Galway',
        country: 'Ireland',
        timezone: 'Europe/Dublin',
        description: 'West coast city with tourist traffic',
        areas: [
          {
            id: 'galway-city-centre',
            name: 'Galway City Centre',
            description: 'Historic centre with narrow streets',
            streets: [
              {
                id: 'eyre-square',
                name: 'Eyre Square',
                type: 'intersection',
                description: 'Main city square intersection',
                coordinates: { lat: 53.2743, lng: -9.0497 },
                speedLimit: 30,
                lanes: 2,
                hasPedestrians: true,
                trafficDensity: 'high',
                specialFeatures: ['Tourist area', 'Bus terminus']
              },
              {
                id: 'salmon-weir-bridge',
                name: 'Salmon Weir Bridge',
                type: 't-junction',
                description: 'Historic bridge with T-junction',
                coordinates: { lat: 53.2754, lng: -9.0535 },
                speedLimit: 30,
                lanes: 1,
                hasPedestrians: true,
                trafficDensity: 'medium',
                specialFeatures: ['Single lane bridge', 'Pedestrian priority']
              }
            ]
          }
        ]
      }
    ]
  },
  
  // =========================================================================
  // UNITED KINGDOM
  // =========================================================================
  {
    id: 'uk',
    name: 'United Kingdom',
    code: 'GB',
    drivingSide: 'left',
    cities: [
      {
        id: 'london',
        name: 'London',
        country: 'United Kingdom',
        timezone: 'Europe/London',
        description: 'Major world city with complex road network',
        areas: [
          {
            id: 'westminster',
            name: 'Westminster',
            description: 'Central London government district',
            streets: [
              {
                id: 'parliament-square',
                name: 'Parliament Square',
                type: 'roundabout',
                description: 'Iconic roundabout near Big Ben',
                coordinates: { lat: 51.4999, lng: -0.1246 },
                speedLimit: 30,
                lanes: 3,
                hasPedestrians: true,
                trafficDensity: 'high',
                specialFeatures: ['Tourist area', 'Security checkpoints']
              },
              {
                id: 'trafalgar-square',
                name: 'Trafalgar Square',
                type: 'roundabout',
                description: 'Major tourist roundabout',
                coordinates: { lat: 51.5080, lng: -0.1281 },
                speedLimit: 20,
                lanes: 2,
                hasPedestrians: true,
                trafficDensity: 'high',
                specialFeatures: ['Congestion charge zone', 'Bus routes']
              }
            ]
          },
          {
            id: 'm25',
            name: 'M25 Motorway',
            description: 'London orbital motorway',
            streets: [
              {
                id: 'm25-junction-28',
                name: 'M25 Junction 28 (Brentwood)',
                type: 'merge',
                description: 'Major interchange with A12',
                coordinates: { lat: 51.6100, lng: 0.2834 },
                speedLimit: 70,
                lanes: 4,
                hasPedestrians: false,
                trafficDensity: 'high',
                specialFeatures: ['Smart motorway', 'Variable speed limits']
              }
            ]
          }
        ]
      }
    ]
  },

  // =========================================================================
  // GERMANY
  // =========================================================================
  {
    id: 'germany',
    name: 'Germany',
    code: 'DE',
    drivingSide: 'right',
    cities: [
      {
        id: 'munich',
        name: 'Munich',
        country: 'Germany',
        timezone: 'Europe/Berlin',
        description: 'Major German city with excellent infrastructure',
        areas: [
          {
            id: 'munich-city-centre',
            name: 'City Centre',
            description: 'Historic centre with modern traffic systems',
            streets: [
              {
                id: 'marienplatz',
                name: 'Marienplatz',
                type: 'intersection',
                description: 'Central square with limited traffic',
                coordinates: { lat: 48.1371, lng: 11.5754 },
                speedLimit: 30,
                lanes: 2,
                hasPedestrians: true,
                trafficDensity: 'low',
                specialFeatures: ['Pedestrian zone', 'U-Bahn access']
              }
            ]
          },
          {
            id: 'a99-autobahn',
            name: 'A99 Autobahn',
            description: 'Munich ring autobahn',
            streets: [
              {
                id: 'a99-highway',
                name: 'A99 Section',
                type: 'highway',
                description: 'High-speed autobahn section',
                coordinates: { lat: 48.2000, lng: 11.6500 },
                speedLimit: 130,
                lanes: 3,
                hasPedestrians: false,
                trafficDensity: 'medium',
                specialFeatures: ['No speed limit sections', 'Autobahn rules']
              }
            ]
          }
        ]
      }
    ]
  },

  // =========================================================================
  // UNITED STATES
  // =========================================================================
  {
    id: 'usa',
    name: 'United States',
    code: 'US',
    drivingSide: 'right',
    cities: [
      {
        id: 'san-francisco',
        name: 'San Francisco',
        country: 'United States',
        timezone: 'America/Los_Angeles',
        description: 'Tech hub with challenging terrain',
        areas: [
          {
            id: 'downtown-sf',
            name: 'Downtown',
            description: 'Financial district with steep hills',
            streets: [
              {
                id: 'market-street',
                name: 'Market Street',
                type: 'intersection',
                description: 'Main artery through downtown',
                coordinates: { lat: 37.7879, lng: -122.4074 },
                speedLimit: 25,
                lanes: 4,
                hasPedestrians: true,
                trafficDensity: 'high',
                specialFeatures: ['MUNI light rail', 'Bike lanes', 'Cable cars nearby']
              },
              {
                id: 'lombard-street',
                name: 'Lombard Street',
                type: 'intersection',
                description: 'Famous crooked street intersection',
                coordinates: { lat: 37.8021, lng: -122.4187 },
                speedLimit: 15,
                lanes: 1,
                hasPedestrians: true,
                trafficDensity: 'low',
                specialFeatures: ['Steep grade', 'Hairpin turns', 'Tourist traffic']
              }
            ]
          },
          {
            id: 'bay-bridge',
            name: 'Bay Bridge Area',
            description: 'Bridge approach and highway connections',
            streets: [
              {
                id: 'bay-bridge-merge',
                name: 'Bay Bridge Toll Plaza',
                type: 'merge',
                description: 'Multi-lane merge at toll plaza',
                coordinates: { lat: 37.7983, lng: -122.3778 },
                speedLimit: 50,
                lanes: 6,
                hasPedestrians: false,
                trafficDensity: 'high',
                specialFeatures: ['Toll collection', 'FasTrak lanes', 'High volume merge']
              }
            ]
          }
        ]
      },
      {
        id: 'austin',
        name: 'Austin',
        country: 'United States',
        timezone: 'America/Chicago',
        description: 'Texas capital with growing AV testing programs',
        areas: [
          {
            id: 'downtown-austin',
            name: 'Downtown Austin',
            description: 'Central business district',
            streets: [
              {
                id: 'congress-avenue',
                name: 'Congress Avenue',
                type: 'intersection',
                description: 'Main downtown street',
                coordinates: { lat: 30.2672, lng: -97.7431 },
                speedLimit: 30,
                lanes: 4,
                hasPedestrians: true,
                trafficDensity: 'medium',
                specialFeatures: ['State Capitol view', 'Events traffic']
              }
            ]
          },
          {
            id: 'i35',
            name: 'I-35 Corridor',
            description: 'Major interstate highway',
            streets: [
              {
                id: 'i35-highway',
                name: 'I-35 Highway Section',
                type: 'highway',
                description: 'Interstate highway segment',
                coordinates: { lat: 30.2900, lng: -97.7200 },
                speedLimit: 65,
                lanes: 4,
                hasPedestrians: false,
                trafficDensity: 'high',
                specialFeatures: ['Managed lanes', 'Heavy truck traffic']
              }
            ]
          }
        ]
      }
    ]
  }
];

// ============================================================================
// HELPER FUNCTIONS
// ============================================================================

export const getAllCountries = (): Country[] => LOCATIONS;

export const getCountryById = (countryId: string): Country | undefined =>
  LOCATIONS.find(c => c.id === countryId);

export const getCitiesByCountry = (countryId: string): City[] =>
  getCountryById(countryId)?.cities || [];

export const getCityById = (countryId: string, cityId: string): City | undefined =>
  getCitiesByCountry(countryId).find(c => c.id === cityId);

export const getAreasByCity = (countryId: string, cityId: string): Area[] =>
  getCityById(countryId, cityId)?.areas || [];

export const getAreaById = (countryId: string, cityId: string, areaId: string): Area | undefined =>
  getAreasByCity(countryId, cityId).find(a => a.id === areaId);

export const getStreetsByArea = (countryId: string, cityId: string, areaId: string): Street[] =>
  getAreaById(countryId, cityId, areaId)?.streets || [];

export const getStreetById = (countryId: string, cityId: string, areaId: string, streetId: string): Street | undefined =>
  getStreetsByArea(countryId, cityId, areaId).find(s => s.id === streetId);

// Get full location path for display
export const getLocationPath = (
  countryId: string,
  cityId: string,
  areaId: string,
  streetId: string
): string => {
  const country = getCountryById(countryId);
  const city = getCityById(countryId, cityId);
  const area = getAreaById(countryId, cityId, areaId);
  const street = getStreetById(countryId, cityId, areaId, streetId);
  
  if (!country || !city || !area || !street) return 'Unknown Location';
  
  return `${street.name}, ${area.name}, ${city.name}, ${country.name}`;
};
