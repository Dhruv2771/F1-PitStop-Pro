import pandas as pd

try:
    pit_stops = pd.read_csv('f1_dataset/pit_stops.csv')
    results = pd.read_csv('f1_dataset/results.csv')
    drivers = pd.read_csv('f1_dataset/drivers.csv')
    races = pd.read_csv('f1_dataset/races.csv')
    constructors = pd.read_csv('f1_dataset/constructors.csv')

    drivers['driver_name'] = drivers['forename'] + ' ' + drivers['surname']
    results_full = pd.merge(results, drivers[['driverId', 'driver_name']], on='driverId')
    results_full = pd.merge(results_full, constructors[['constructorId', 'name']], on='constructorId')
    results_full = results_full.rename(columns={'name': 'team'})

    pit_stops_full = pd.merge(pit_stops, drivers[['driverId', 'driver_name']], on='driverId')
    pit_stops_full = pd.merge(pit_stops_full, races[['raceId', 'year', 'name']], on='raceId')
    pit_stops_full = pit_stops_full.rename(columns={'name': 'race_name'})

    model_data = pd.merge(pit_stops_full, results_full[['raceId', 'driverId', 'grid', 'points', 'laps']], on=['raceId', 'driverId'], how='left')

    print('model_data shape:', model_data.shape)
    model_data = model_data.dropna()
    print('after dropna:', model_data.shape)

    if model_data.shape[0] > 0:
        print('columns:', list(model_data.columns))
        print('sample lap values:', model_data['lap'].head().tolist())
        print('data types:')
        print(model_data[['year', 'grid', 'stop', 'laps']].dtypes)
    else:
        print('no data after dropna')

except Exception as e:
    print('Error:', str(e))
