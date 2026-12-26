"""Rebuild data/*.csv for the major projects from their public sources (needs pandas and internet). Then re-check the numbers quoted in content/majors.js."""
import pandas as pd, pathlib, json, urllib.request, sys
R = pathlib.Path(__file__).resolve().parent.parent / 'data'; R.mkdir(exist_ok=True); G = 'https://raw.githubusercontent.com/'
src = lambda name, url: (pathlib.Path(sys.argv[1]) / name) if len(sys.argv) > 1 else G + url
# 1 Our World in Data, energy data (CC BY 4.0). Regions such as "Asia" and "World" stay in, with no code, as in the source.
e = pd.read_csv(src('energy.csv', 'owid/energy-data/master/owid-energy-data.csv'))
e = e[(e.year >= 2015) & e.solar_electricity.notna() & e.electricity_demand.notna()]
e = e.rename(columns=dict(iso_code='code', electricity_demand='demand_twh', solar_electricity='solar_twh', gas_electricity='gas_twh', coal_electricity='coal_twh', net_elec_imports='imports_twh'))
e[['country', 'code', 'year', 'population', 'demand_twh', 'solar_twh', 'gas_twh', 'coal_twh', 'imports_twh']].to_csv(R / 'energy.csv', index=False, float_format='%.10g')
# 2 LiteLLM price list (MIT). Prices are changed to US dollars per million tokens. Same model sold by several providers = several rows.
u = src('prices.json', 'BerriAI/litellm/main/model_prices_and_context_window.json'); j = json.loads(pathlib.Path(u).read_text() if isinstance(u, pathlib.Path) else urllib.request.urlopen(u).read())
yes = lambda v, k: 'yes' if v.get(k) else 'no'
rows = [dict(model=k, provider=v.get('litellm_provider'), input_usd=v.get('input_cost_per_token'), output_usd=v.get('output_cost_per_token'), context_tokens=v.get('max_input_tokens'), max_output=v.get('max_output_tokens'), reads_images=yes(v, 'supports_vision'), uses_tools=yes(v, 'supports_function_calling'), reasoning=yes(v, 'supports_reasoning'), retires_on=v.get('deprecation_date')) for k, v in j.items() if v.get('mode') == 'chat' and k != 'sample_spec']
a = pd.DataFrame(rows); a[['input_usd', 'output_usd']] = (a[['input_usd', 'output_usd']].astype(float) * 1e6).round(4)
for c in ('context_tokens', 'max_output'): a[c] = pd.to_numeric(a[c], errors='coerce').astype('Int64')
a.to_csv(R / 'ai_prices.csv', index=False)
# 3 Johns Hopkins measles data (CC BY 4.0): new confirmed cases by place and date reported.
m = pd.read_csv(src('measles.csv', 'CSSEGISandData/measles_data/main/measles_county_all_updates.csv'))
m.rename(columns=dict(location_name='place', location_id='place_id', location_type='type', value='cases')).drop(columns='outcome_type').to_csv(R / 'measles.csv', index=False)
