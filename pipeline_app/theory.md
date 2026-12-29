# Pipeline size optimizer: physics and optimization explained

Dec 28, 2026

## The big picture

The simulator answers one question: for a given pipe and flow, what inlet pressure (backpressure) is needed to deliver the fluid at the arrival pressure? The optimizer then asks which pipes keep that answer, and three other checks, within limits.

The model is **steady state** and **one dimensional**. Oil, water and gas flow from a subsea inlet, along the seabed, then up a vertical riser to the platform.

| File                     | Job                                                                                |
|--------------------------|------------------------------------------------------------------------------------|
| pipeline_optimizer_v2.py | Physics: fluid properties, two-phase flow, temperature, pressure march, features   |
| run_pipeline_v2.py       | Trains the ML surrogate, sets the limits, runs Case A and Case B, draws charts 1–5 |
| length_envelope.py       | Feasible length range for each diameter and seabed shape (chart 6)                 |
| design_map.py            | Best diameter over a grid of rates and lengths (chart 7)                           |
| optimum_design.py        | Longest length and best diameter across varying conditions (charts 8–9)            |

| Input                            | Symbol in code | Meaning and main effect                             |
|----------------------------------|----------------|-----------------------------------------------------|
| Inner diameter, in               | D_in           | Sets velocity, friction, erosion and heat loss area |
| Pipeline length, km              | L_km           | Adds friction and cooling                           |
| Liquid rate, stb/d               | Q              | Oil plus water at stock tank conditions             |
| Gas-oil ratio, scf/STB           | GOR            | Total gas produced per barrel of oil                |
| Water cut                        | WC             | Water fraction of the liquid                        |
| Oil gravity, °API                | API            | Higher means lighter, thinner oil                   |
| Gas gravity                      | gas_sg         | Gas density relative to air                         |
| Heat transfer coefficient, W/m²K | U              | Low means well insulated                            |
| Inlet and sea temperature, °C    | T_in, T_sea    | Start and surroundings of the cooling curve         |
| Arrival pressure, bar            | P_arr          | Pressure held at the platform                       |
| Riser height, m                  | riser_H        | Water depth climbed at the end                      |
| Seabed shape                     | dz, n, A, phi  | Net rise, number of undulations, amplitude, phase   |

## Seabed profile and fluid properties

### Seabed profile

make_profile builds 121 elevation points (120 segments) along the route, with s running from 0 to 1:

$$z(s) = dz\text{ }s + A\text{ }\sin(2\pi ns + \phi)\text{ }\sin(\pi s)$$

The first term is the steady rise or fall. The second adds waves, and the factor sin(πs) fades them to zero at both ends. bathy_features summarises the shape: net rise, total climb, total descent, depth of the lowest point and number of dips.

### Fluid properties, recalculated in every segment

Pressure and temperature change along the line, so \_seg_props recomputes the properties each time.

| Term        | Meaning                                                  | Method in the code                            |
|-------------|----------------------------------------------------------|-----------------------------------------------|
| g_o         | Oil specific gravity                                     | 141.5 / (131.5 + API)                         |
| Rs          | Gas still dissolved in the oil, scf/STB. Never above GOR | Standing                                      |
| Bo          | Oil volume swelling from dissolved gas and heat          | Standing                                      |
| rho_o       | Live oil density                                         | Mass of oil plus dissolved gas, divided by Bo |
| mu_od, mu_o | Dead and gas-saturated oil viscosity                     | Beggs–Robinson                                |
| rho_w, mu_w | Water density (fixed, 1020 kg/m³) and viscosity          | Temperature formula for viscosity             |
| Ppc, Tpc    | Gas pseudo-critical pressure and temperature             | Sutton                                        |
| z           | Gas compressibility factor, limited to 0.3–1.2           | Papay                                         |
| rho_g       | Gas density                                              | Real gas law                                  |
| mu_g        | Gas viscosity                                            | Lee–Gonzalez–Eakin                            |

The two central relations are Standing’s solution gas and the real gas law:

$$R_{s} = \gamma_{g}\left\lbrack \left( \frac{p}{18.2} + 1.4 \right)10^{\text{ }0.0125\text{ }API - 0.00091\text{ }T_{F}} \right\rbrack^{1.2048}$$

$$\rho_{g} = \frac{p\text{ }M}{z\text{ }R\text{ }T},\text{\quad\quad}M = 28.97\text{ }\gamma_{g}$$

### In-situ flow rates

- **Free gas** is (GOR − Rs) × oil rate. It is converted to actual volume with the gas formation volume factor, Bg.

- **Oil volume** is the stock tank rate × Bo. Water is taken as incompressible.

- **Liquid density** is the volume average of oil and water.

- **Liquid viscosity** depends on the in-situ water fraction. Up to 0.5, water droplets thicken the oil: μ = μo·e^(3φ)\[Richardson’s exponential model with k=3\]. From 0.8, water is continuous: μ = μw·(1 + 2.5(1 − φ)). Between them the code interpolates on a log scale. This blend is a simplified rule, not a published correlation.

At high pressure more gas stays dissolved, so there is less free gas and lower velocity. Near the platform pressure drops, gas comes out and expands, and the mixture speeds up.

## Multiphase flow (Beggs and Brill method)

Gas moves faster than liquid, so liquid lags behind and occupies more of the pipe than its share of the flow. The method finds that fraction first, then friction and gravity.

### Velocities and dimensionless numbers

| Term     | Formula               | Meaning                                                   |
|----------|-----------------------|-----------------------------------------------------------|
| vsl, vsg | q / pipe area         | Superficial velocity: as if each phase had the whole pipe |
| vm       | vsl + vsg             | Mixture velocity                                          |
| lam (λ)  | vsl / vm              | No-slip holdup: liquid share if both moved together       |
| Fr       | vm² / (g D)           | Froude number: inertia against gravity                    |
| NLv      | vsl (ρL / (g σ))^0.25 | Liquid velocity number; σ = 0.03 N/m                      |

### Flow pattern

The boundaries L1 to L4 are power laws of λ. Comparing Fr with them gives the pattern.

| Pattern      | What it looks like                  | Condition                                        |
|--------------|-------------------------------------|--------------------------------------------------|
| Segregated   | Liquid at the bottom, gas on top    | λ \< 0.01 and Fr \< L1, or λ ≥ 0.01 and Fr \< L2 |
| Transition   | Between segregated and intermittent | λ ≥ 0.01 and L2 ≤ Fr ≤ L3                        |
| Intermittent | Slugs and plugs                     | Fr above L3, up to L1 (λ \< 0.4) or L4 (λ ≥ 0.4) |
| Distributed  | Bubbles or mist, well mixed         | All other cases                                  |

### Liquid holdup (HL)

First the horizontal holdup, with constants a, b, c for each pattern, then a correction ψ for the slope angle θ:

$$H_{L0} = \frac{a\text{ }\lambda^{b}}{Fr^{c}},\text{\quad\quad}H_{L} = H_{L0}\text{ }\psi$$

$$\psi = 1 + C\left\lbrack \sin(1.8\theta) - 0.333\text{ }\sin^{3}(1.8\theta) \right\rbrack$$

C depends on the pattern, on λ, NLv and Fr, and on whether flow is uphill or downhill. In the transition region the segregated and intermittent values are blended. The code keeps HL at or just below λ as a minimum, and at most 1.

### The three parts of the pressure gradient

$$\frac{dp}{dx} = \frac{(dp/dx)_{fric} + (dp/dx)_{grav}}{1 - E_{k}}$$

**Friction.** Energy lost to wall drag:

$$\left( \frac{dp}{dx} \right)_{fric} = \frac{f_{tp}\text{ }\rho_{ns}\text{ }v_{m}^{2}}{2D},\text{\quad\quad}f_{tp} = f_{n}\text{ }e^{S}$$

- ρns and μns are no-slip mixture values (weighted by λ). Re = ρns vm D / μns.

- fn is the Darcy friction factor from Swamee–Jain, with wall roughness 45 µm.

- S raises or lowers friction for slip. It depends on y = λ / HL².

**Gravity.** Weight of the mixture along the slope. It uses the slip density, so trapped liquid makes it heavier:

$$\left( \frac{dp}{dx} \right)_{grav} = \rho_{s}\text{ }g\text{ }\sin\theta,\text{\quad\quad}\rho_{s} = \rho_{L}H_{L} + \rho_{g}(1 - H_{L})$$

**Acceleration.** Expanding gas speeds up the flow, which costs extra pressure. Ek = ρs vm vsg / p, capped at 0.9.

Friction grows roughly with Q²·L / D⁵, so a slightly smaller pipe raises it sharply. Gravity depends mainly on height and fluid density. In deep water the riser often dominates.

## Temperature and the pressure march

### Temperature

The fluid cools exponentially towards sea temperature:

$$T(x) = T_{sea} + (T_{in} - T_{sea})\text{ }e^{- x/L_{c}},\text{\quad\quad}L_{c} = \frac{\dot{m}c_{p}}{\pi DU}$$

- **ṁcp** is the heat carried per degree: oil (cp 2100 J/kg·K), water (4180) and gas (2300).

- **Lc** is the cooling length. A high rate gives a long Lc and warm arrival. A large diameter or high U gives a short Lc and cold arrival.

- thermal() gives the same result in closed form, plus the average temperature of the line.

### Marching the pressure

The arrival pressure is known and the inlet pressure is not, so simulate starts at the platform and works upstream.

<img src="/tmp/media/media/image1.png" style="width:6.5in;height:2.57292in" alt="pressure march" />

In each segment the code guesses the average pressure, computes properties and gradient, and updates the pressure drop. It does this three times, then moves to the next segment.

| Output           | Meaning                                                                                                     |
|------------------|-------------------------------------------------------------------------------------------------------------|
| P_in             | Inlet pressure needed, bar (the backpressure)                                                               |
| T_arr            | Arrival temperature, °C                                                                                     |
| ero_ratio        | Highest value of vm·√ρns / 122 along the line (API RP 14E, C = 122 in SI units). Above 1 means erosion risk |
| v_min            | Lowest mixture velocity, m/s                                                                                |
| HL_mean          | Length-weighted average holdup                                                                              |
| dP_fric, dP_grav | Friction and gravity parts, each including the acceleration correction                                      |
| valid            | False if pressure fell below 1 bar                                                                          |

So P_in = P_arr + dP_fric + dP_grav.

## Limits and the ML surrogate

A design is **feasible** only if it passes all four checks.

| Check           | Limit     | Physical reason                                | Usually fails when                |
|-----------------|-----------|------------------------------------------------|-----------------------------------|
| P_in + P_MARGIN | ≤ 120 bar | The wells can only push so hard                | Pipe small, line long, riser tall |
| T_arr           | ≥ 25 °C   | Below this, wax or hydrates may form           | Low rate, long line, large pipe   |
| ero_ratio       | ≤ 1       | Fast mixture wears the wall                    | Pipe small, much gas              |
| v_min           | ≥ 1 m/s   | Slow flow lets water, solids and liquid settle | Pipe large, rate low              |

binding() names the checks that fail. P_MARGIN is 0 by default.

### Training data

build_dataset samples 16 variables with Latin hypercube sampling, which spreads points evenly. Rate and GOR are sampled on a log scale. run_pipeline_v2.py draws 150,000 cases and keeps the valid ones up to 300 bar. If pipesim_dataset.csv exists, it trains on that instead.

### Features

add_features gives the model nine raw inputs plus physics shortcuts.

| Feature               | Formula                     | Stands for                         |
|-----------------------|-----------------------------|------------------------------------|
| vel_idx               | Q / D²                      | Velocity                           |
| fric_idx              | Q² L / D⁵                   | Friction loss                      |
| gas_idx               | Q (1 − WC) GOR / (P_arr D²) | Gas velocity                       |
| T_arr_est, T_mean_est | Closed-form cooling         | Temperature                        |
| head_liq_bar          | ρliq g (riser + net rise)   | Hydrostatic head if full of liquid |
| riser_liq_bar         | ρliq g × riser              | Riser head alone                   |

### Models

- The models are histogram gradient boosting: many small decision trees, each correcting the last.

- Backpressure is P_arr + friction model (trained on the log) + gravity model, averaged over 3 seeds.

- Erosion ratio and minimum velocity each have one model. Arrival temperature uses the formula.

- Testing uses a 20% hold-out, with error below 160 bar and agreement on the feasible call. A second test trains on lines up to 60 km and predicts longer ones.

- Permutation importance shuffles one input at a time and measures how much the error grows.

## How diameter and length are optimized

The method is an **exhaustive search**: it tries every option and filters by the limits. It uses no gradient solver. This suits the problem, because only a few pipe sizes exist (4, 5, 6, 8, 10, 12, 14, 16, 20, 24 in).

<img src="/tmp/media/media/image2.png" style="width:6.5in;height:3.59821in" alt="optimization steps" />

This is the procedure in optimum_design.py.

### Why a middle diameter wins

At 25,000 stb/d and GOR 800, other inputs at base:

| Diameter      | Longest length | What stops it                        |
|---------------|----------------|--------------------------------------|
| 4, 5 in       | Not feasible   | Backpressure and erosion             |
| 6 in          | Not feasible   | Erosion                              |
| 8 in          | 20 km          | Backpressure                         |
| 10 in         | 55 km (best)   | Backpressure and arrival temperature |
| 12 in         | 45 km          | Arrival temperature                  |
| 14 in         | 19 km          | Low velocity                         |
| 16, 20, 24 in | Not feasible   | Low velocity                         |

Going bigger cuts friction and erosion, but the fluid moves slower and cools faster. The best size balances these.

### Three versions of the question

| Script                     | Question                                               | Rule                                                         |
|----------------------------|--------------------------------------------------------|--------------------------------------------------------------|
| run_pipeline_v2.py, Case A | Which sizes work on one 40 km route?                   | Check each size; show cost and failed limit                  |
| Case B                     | What rate range suits each route and size?             | 80 rates; report lowest and highest feasible                 |
| length_envelope.py         | How long can each size be?                             | 99 lengths; first and last feasible, and what ends the range |
| design_map.py              | Smallest size at each rate and length? Furthest reach? | 30 rates × 40 lengths × 10 sizes                             |
| optimum_design.py          | The same, for any conditions                           | Search on the simulator; reach and best size                 |

**Two meanings of optimum.** For a fixed length, the answer is the smallest feasible diameter. The cost proxy (1 + 0.12 D) × L rises with size, so smallest means cheapest. For maximum reach, the answer is the size with the longest feasible length.

### The ML optimizer

optimum_design.py also trains two models on 20,000 scenarios. A classifier says whether a size is usable at all. A regressor says how far it reaches. Running both for all ten sizes and taking the largest gives the recommendation.

On 4,000 unseen scenarios it picked the exact best size 92% of the time, and always within one size. The mean length error was 2.8 km. Both figures count cases where some size works. The ask command does not use ML; it simulates directly.

## Assumptions and weak points

Use the results to compare options, not as final design values. Check selected cases against PIPESIM or field data.

| Simplification                                | Why it matters                                                         |
|-----------------------------------------------|------------------------------------------------------------------------|
| Steady state only                             | No slugging, start-up, shutdown or cooldown                            |
| Holdup held at about λ or above               | Downhill holdup can be lower than this in the standard method          |
| No Payne holdup correction                    | Holdup, and so gravity loss, may differ from corrected Beggs and Brill |
| Friction formula is for turbulent flow        | Viscous, low-rate cases may be laminar                                 |
| Simple water and oil viscosity blend          | Real emulsions can be much thicker                                     |
| No Joule–Thomson or elevation cooling         | Arrival temperature may be optimistic with much gas                    |
| Same U and sea temperature for line and riser | Real values vary with depth and insulation                             |
| Fixed 25 °C limit                             | Real hydrate and wax limits depend on pressure and fluid               |
| Limits and cost are placeholders              | Every length and best size depends on them                             |

Two points in the code need care:

- **Case B rate grid.** It starts at 500 stb/d, but training starts at 1,000. Surrogate results below 1,000 are extrapolation.

- **Reach is the longest feasible length.** It does not prove every shorter length works. Check the required length directly, for example with ask --L 40.
