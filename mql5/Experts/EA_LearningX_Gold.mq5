//+------------------------------------------------------------------+
//|                                          EA_LearningX_Gold.mq5   |
//|   Autonomous XAUUSD Execution & Management EA for Exness MT5     |
//|   Reads AI macro/news/sentiment signals from Python via          |
//|   FILE_COMMON/EA-LearningX and manages Market, Buy/Sell Limit,   |
//|   SL, TP, Break-Even (BE), Trailing Stop, and Exness HMR guards. |
//+------------------------------------------------------------------+
#property copyright "EA-LearningX"
#property version   "1.00"

#include <Trade\Trade.mqh>
#include <Trade\PositionInfo.mqh>
#include <Trade\OrderInfo.mqh>
#include "..\Include\JsonLite.mqh"

//--- Enums
enum ENUM_LOT_MODE
  {
   LOT_DYNAMIC_RISK = 0, // Dynamic Risk (% Equity / Effective Stop)
   LOT_FIXED        = 1  // Fixed Lot Size
  };

//--- Inputs
input group "=== General & Bridge ==="
input long   InpMagicNumber         = 20261114;      // Magic Number
input string InpBridgeFolder        = "EA-LearningX";// Subfolder inside Common\Files
input int    InpTimerSeconds        = 1;             // Bridge poll & state sync interval (sec)

input group "=== Risk & Exness Safety ==="
input ENUM_LOT_MODE InpLotMode            = LOT_DYNAMIC_RISK; // Lot Sizing Mode
input double        InpFixedLot           = 0.05;             // Starter Fixed Lot (used when LOT_FIXED)
input double        InpRiskPercent        = 8.0;              // Risk per trade (% of equity fallback when lot_scale unset)
input double        InpMaxLotSize         = 0.84;             // Hard max lot cap (0.56 * 1.50x max equity scale)
input double        InpMaxSpreadUSD       = 0.60;             // Max allowed spread in USD (e.g. 0.60 = 60 cents)
input double        InpMaxDailyLossPct    = 15.0;             // Daily max REALIZED balance loss halt (% of day start)
input double        InpEmergencyFloatLossPct = 20.0;          // Emergency FLOATING equity loss halt (% of day start; 0=off)
input double        InpMaxRiskPerTradePct = 9.0;              // Hard max risk per trade (% equity, 0=off; caps wide-SL tail)
input double        InpPeakGivebackHaltPct = 15.0;            // Intraday realized peak-balance trailing halt (% drop from day peak; 0=off)
input double        InpMaxEntryDriftUSD     = 1.50;           // Max allowed price drift from signal entry on market orders (USD, 0=off)
input int           InpFridayFlattenHourUTC = 20;             // Friday pre-close auto-flatten UTC hour (<0=off; 20:30 UTC = 03:30 WIB Sat)
input int           InpFridayFlattenMinUTC  = 30;             // Friday pre-close auto-flatten UTC minute
input int           InpMaxOpenPositions   = 4;                // Max concurrent unheld BE-locked pyramid positions (B2: up to 4)
input int           InpMaxPendingOrders   = 2;                // Max concurrent pending orders (legacy AI limit mode)
input bool          InpCloseOnOppositeBias= false;            // Close open trade if AI reverses strongly

input group "=== Variant E: Split TP1/TP2 + Post-TP1 Runner Trail ==="
input bool   InpUsePartialTP        = true;          // Enable 50% partial close at TP1 + BE + breathing ATR runner trail
input double InpMinSplitLot         = 0.42;          // Base min Cent lot at InpLotScaleBaseEq (scales 0.42-0.56)
input double InpBaseLotMax          = 0.56;          // Base max Cent lot at InpLotScaleBaseEq (before equity mult)
input double InpLotScaleBaseEq      = 5000.0;        // Equity anchor for dynamic lot scaling (0=disabled)
input double InpLotScaleMinMult     = 0.50;          // Drawdown lot scale floor (0.50x -> 0.21-0.28)
input double InpLotScaleMaxMult     = 1.50;          // Growth lot scale cap (1.50x -> 0.63-0.84)
input double InpPostTP1_BE_USD      = 0.30;          // BE profit lock buffer (+USD) immediately after TP1 hits
input double InpRunnerTrailStepUSD  = 0.25;          // Min SL ratchet step while trailing runner after TP1 (USD)
input int    InpPreBeTimeStopMin    = 30;            // Pre-BE adverse time-stop in minutes (0=off; cuts underwater pre-TP1 trades)

input group "=== Fallback SL/TP (if AI omits) ==="
input double InpFallbackSL_USD      = 12.00;         // Fallback Stop Loss distance (USD)
input double InpFallbackTP_USD      = 24.00;         // Fallback Take Profit distance (USD)

//--- Globals
CTrade        g_trade;
CPositionInfo g_pos;
COrderInfo    g_ord;

string   g_signal_path;
string   g_command_path;
string   g_state_path;
string   g_context_path;

string   g_last_signal_id   = "";
string   g_last_command_id  = "";
string   g_ai_bias          = "NEUTRAL";
string   g_ai_reason        = "ML Variant E Ready";
bool     g_paused_by_user   = false;
long     g_blackout_until   = 0;

int      g_last_day_of_year = -1;
double   g_daily_start_eq   = 0.0;
double   g_daily_peak_bal   = 0.0;
bool     g_daily_halt       = false;
double   g_last_cmd_hash    = 0.0;
long     g_last_cmd_ts      = 0;
datetime g_last_context_bar = 0;
ulong    g_last_bridge_poll_ms = 0;
string   g_cached_closed_deals_json = "[]";
long     g_last_deals_refresh_utc   = 0;
int      g_last_deals_pos_count     = -1;

//+------------------------------------------------------------------+
//| Helper: Normalize price to symbol digits & tick size             |
//+------------------------------------------------------------------+
double NormPrice(const double price)
  {
   double tick_size = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   int digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
   if(tick_size > 0.0)
      return NormalizeDouble(MathRound(price / tick_size) * tick_size, digits);
   return NormalizeDouble(price, digits);
  }

//+------------------------------------------------------------------+
//| Helper: Select supported Exness filling mode                     |
//+------------------------------------------------------------------+
void ConfigureFillingMode()
  {
   long filling = SymbolInfoInteger(_Symbol, SYMBOL_FILLING_MODE);
   if((filling & SYMBOL_FILLING_IOC) == SYMBOL_FILLING_IOC)
      g_trade.SetTypeFilling(ORDER_FILLING_IOC);
   else if((filling & SYMBOL_FILLING_FOK) == SYMBOL_FILLING_FOK)
      g_trade.SetTypeFilling(ORDER_FILLING_FOK);
   else
      g_trade.SetTypeFilling(ORDER_FILLING_RETURN);
  }

//+------------------------------------------------------------------+
//| Helper: Check/reset/persist daily equity baseline & halt state   |
//+------------------------------------------------------------------+
string DailyDoyKey()     { return "LX_DAY_DOY_"     + IntegerToString(InpMagicNumber); }
string DailyStartEqKey() { return "LX_DAY_EQ_"      + IntegerToString(InpMagicNumber); }
string DailyPeakBalKey() { return "LX_DAY_PEAK_"    + IntegerToString(InpMagicNumber); }
string DailyHaltKey()    { return "LX_DAY_HALT_"    + IntegerToString(InpMagicNumber); }
string PausedStateKey()  { return "LX_PAUSED_"      + IntegerToString(InpMagicNumber); }
string LastCmdHashKey()  { return "LX_LASTCMD_H_"   + IntegerToString(InpMagicNumber); }
string LastCmdTsKey()    { return "LX_LASTCMD_TS_"  + IntegerToString(InpMagicNumber); }

double HashCommandId(const string s)
  {
   ulong h = (ulong)1469598103934665603;
   int len = StringLen(s);
   for(int i = 0; i < len; i++)
     {
      h ^= (ulong)StringGetCharacter(s, i);
      h *= (ulong)1099511628211;
     }
   // Mask to 48 bits so conversion to IEEE-754 double (53-bit significand) is exact
   h &= (ulong)0x0000FFFFFFFFFFFF;
   if(h == 0) h = 1;
   return (double)h;
  }

void SaveControlState()
  {
   GlobalVariableSet(PausedStateKey(), g_paused_by_user ? 1.0 : 0.0);
   if(g_last_cmd_hash > 0.0)
      GlobalVariableSet(LastCmdHashKey(), g_last_cmd_hash);
   if(g_last_cmd_ts > 0)
      GlobalVariableSet(LastCmdTsKey(), (double)g_last_cmd_ts);
  }

void LoadControlState()
  {
   if(GlobalVariableCheck(PausedStateKey()))
      g_paused_by_user = (GlobalVariableGet(PausedStateKey()) >= 0.5);
   if(GlobalVariableCheck(LastCmdHashKey()))
      g_last_cmd_hash = GlobalVariableGet(LastCmdHashKey());
   if(GlobalVariableCheck(LastCmdTsKey()))
      g_last_cmd_ts = (long)MathRound(GlobalVariableGet(LastCmdTsKey()));
  }

void SaveDailyRiskState()
  {
   GlobalVariableSet(DailyDoyKey(), (double)g_last_day_of_year);
   GlobalVariableSet(DailyStartEqKey(), g_daily_start_eq);
   GlobalVariableSet(DailyPeakBalKey(), g_daily_peak_bal);
   GlobalVariableSet(DailyHaltKey(), g_daily_halt ? 1.0 : 0.0);
  }

void LoadDailyRiskState()
  {
   if(GlobalVariableCheck(DailyDoyKey()))
      g_last_day_of_year = (int)MathRound(GlobalVariableGet(DailyDoyKey()));
   if(GlobalVariableCheck(DailyStartEqKey()))
      g_daily_start_eq = GlobalVariableGet(DailyStartEqKey());
   if(GlobalVariableCheck(DailyPeakBalKey()))
      g_daily_peak_bal = GlobalVariableGet(DailyPeakBalKey());
   if(GlobalVariableCheck(DailyHaltKey()))
      g_daily_halt = (GlobalVariableGet(DailyHaltKey()) >= 0.5);
  }

void UpdateDailyRiskState()
  {
   MqlDateTime dt;
   TimeToStruct(TimeGMT(), dt);
   if(g_last_day_of_year != dt.day_of_year || g_daily_start_eq <= 0.0)
     {
      g_last_day_of_year = dt.day_of_year;
      g_daily_start_eq   = AccountInfoDouble(ACCOUNT_BALANCE);
      g_daily_peak_bal   = g_daily_start_eq;
      g_daily_halt       = false;
      SaveDailyRiskState();
     }

   double bal = AccountInfoDouble(ACCOUNT_BALANCE);
   double eq  = AccountInfoDouble(ACCOUNT_EQUITY);
   if(g_daily_peak_bal <= 0.0)
      g_daily_peak_bal = MathMax(g_daily_start_eq, bal);
   if(bal > g_daily_peak_bal)
     {
      g_daily_peak_bal = bal;
      SaveDailyRiskState();
     }

   if(g_daily_start_eq > 0.0 && !g_daily_halt)
     {
      double realized_pct = ((bal - g_daily_start_eq) / g_daily_start_eq) * 100.0;
      double floating_pct = ((eq  - g_daily_start_eq) / g_daily_start_eq) * 100.0;
      double peak_dd_pct  = (g_daily_peak_bal > g_daily_start_eq)
                            ? (((bal - g_daily_peak_bal) / g_daily_peak_bal) * 100.0)
                            : 0.0;
      bool peak_giveback_hit = (InpPeakGivebackHaltPct > 0.0 &&
                                g_daily_peak_bal > g_daily_start_eq &&
                                peak_dd_pct <= -InpPeakGivebackHaltPct);
      if(realized_pct <= -InpMaxDailyLossPct ||
         (InpEmergencyFloatLossPct > 0.0 && floating_pct <= -InpEmergencyFloatLossPct) ||
         peak_giveback_hit)
        {
         g_daily_halt = true;
         SaveDailyRiskState();
         PrintFormat("[EA-LearningX] DAILY LOSS HALT TRIPPED: bal=%.2f eq=%.2f start=%.2f peak_bal=%.2f (real=%.2f%% float=%.2f%% peak_dd=%.2f%%)",
                     bal, eq, g_daily_start_eq, g_daily_peak_bal, realized_pct, floating_pct, peak_dd_pct);
        }
     }
  }

//+------------------------------------------------------------------+
//| Helper: Count EA open positions and pending orders               |
//+------------------------------------------------------------------+
void CountMyOrders(int &open_pos, int &pending_ord)
  {
   open_pos    = 0;
   pending_ord = 0;

   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      if(g_pos.SelectByIndex(i) && g_pos.Symbol() == _Symbol && g_pos.Magic() == InpMagicNumber)
         open_pos++;
     }

   for(int i = OrdersTotal() - 1; i >= 0; i--)
     {
      if(g_ord.SelectByIndex(i) && g_ord.Symbol() == _Symbol && g_ord.Magic() == InpMagicNumber)
         pending_ord++;
     }
  }

//+------------------------------------------------------------------+
//| Helper: Check margin & clamp lot size cleanly                    |
//+------------------------------------------------------------------+
double ClampLotWithMargin(const double raw_lots, const double entry_price, const ENUM_ORDER_TYPE order_type, const bool bypass_min_split = false)
  {
   double min_lot  = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   if(min_lot <= 0.0) min_lot = 0.01;
   double sym_max  = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   double max_lot  = (sym_max > 0.0) ? MathMin(sym_max, InpMaxLotSize) : InpMaxLotSize;
   if(max_lot < min_lot) max_lot = min_lot;
   double step_lot = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   if(step_lot <= 0.0) step_lot = 0.01;

   double lots = MathFloor(raw_lots / step_lot) * step_lot;
   double target_min = min_lot;
   if(!bypass_min_split && InpUsePartialTP && InpMinSplitLot > target_min)
      target_min = MathMin(max_lot, InpMinSplitLot);
   lots = MathMax(target_min, MathMin(max_lot, lots));
   lots = NormalizeDouble(lots, 2);

   // OrderCalcMargin requires ORDER_TYPE_BUY / ORDER_TYPE_SELL (not pending types).
   ENUM_ORDER_TYPE margin_type = (order_type == ORDER_TYPE_SELL || order_type == ORDER_TYPE_SELL_LIMIT || order_type == ORDER_TYPE_SELL_STOP)
                                 ? ORDER_TYPE_SELL
                                 : ORDER_TYPE_BUY;
   double free_margin = AccountInfoDouble(ACCOUNT_MARGIN_FREE);
   double req_margin  = 0.0;
   bool   margin_ok   = false;
   while(lots >= min_lot - 1e-9)
     {
      margin_ok = OrderCalcMargin(margin_type, _Symbol, lots, entry_price, req_margin);
      if(!margin_ok)
        {
         double init_margin = SymbolInfoDouble(_Symbol, SYMBOL_MARGIN_INITIAL);
         if(init_margin > 0.0)
           {
            req_margin = init_margin * lots;
            margin_ok  = true;
           }
         else if(lots <= min_lot + 1e-9 && free_margin > 0.0)
           {
            PrintFormat("[EA-LearningX] OrderCalcMargin err=%d fallback min_lot=%.2f (free=%.2f)", GetLastError(), lots, free_margin);
            return NormalizeDouble(lots, 2);
           }
        }
      if(margin_ok && req_margin <= free_margin * 0.85)
         return NormalizeDouble(lots, 2);
      lots = NormalizeDouble(lots - step_lot, 2);
     }
   PrintFormat("[EA-LearningX] Margin clamp=0: raw=%.5f min=%.2f max=%.2f free=%.2f req=%.2f calcOk=%s err=%d",
               raw_lots, min_lot, max_lot, free_margin, req_margin, margin_ok ? "true" : "false", GetLastError());
   return 0.0;
  }

//+------------------------------------------------------------------+
//| Helper: Dynamic equity-proportional lot multiplier               |
//+------------------------------------------------------------------+
double GetEquityLotMultiplier()
  {
   if(InpLotScaleBaseEq <= 0.0)
      return 1.0;
   double eq = AccountInfoDouble(ACCOUNT_EQUITY);
   if(eq <= 0.0)
      eq = AccountInfoDouble(ACCOUNT_BALANCE);
   if(eq <= 0.0)
      return 1.0;
   double min_m = (InpLotScaleMinMult > 0.0) ? InpLotScaleMinMult : 0.50;
   double max_m = MathMax(min_m, InpLotScaleMaxMult);
   return MathMax(min_m, MathMin(max_m, eq / InpLotScaleBaseEq));
  }

//+------------------------------------------------------------------+
//| Helper: Deterministic lot sizing (confluence range or SL risk)   |
//+------------------------------------------------------------------+
double CalcLossPerLot(const double entry_price, const double sl_price, const ENUM_ORDER_TYPE order_type)
  {
   double sl_dist = MathAbs(entry_price - sl_price);
   if(sl_dist <= _Point)
      return 0.0;

   ENUM_ORDER_TYPE calc_type = (order_type == ORDER_TYPE_SELL || order_type == ORDER_TYPE_SELL_LIMIT || order_type == ORDER_TYPE_SELL_STOP)
                               ? ORDER_TYPE_SELL
                               : ORDER_TYPE_BUY;
   double profit_1_lot = 0.0;
   if(OrderCalcProfit(calc_type, _Symbol, 1.0, entry_price, sl_price, profit_1_lot) && profit_1_lot != 0.0)
      return MathAbs(profit_1_lot);

   double tick_size  = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   double tick_value = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE_LOSS);
   if(tick_value <= 0.0)
      tick_value = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);
   if(tick_size <= 0.0 || tick_value <= 0.0)
      return 0.0;
   return (sl_dist / tick_size) * tick_value;
  }

double CalculateLotSize(const double entry_price, const double sl_price, const ENUM_ORDER_TYPE order_type, const double lot_scale = -1.0)
  {
   if(InpLotMode == LOT_FIXED && InpFixedLot > 0.0)
      return ClampLotWithMargin(InpFixedLot, entry_price, order_type);

   if(lot_scale >= 0.0)
     {
      double clamped_scale = MathMax(0.0, MathMin(1.0, lot_scale));
      double range_min     = (InpMinSplitLot > 0.0) ? InpMinSplitLot : SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
      if(range_min <= 0.0) range_min = 0.01;
      double range_max     = MathMax(range_min, (InpBaseLotMax > 0.0) ? InpBaseLotMax : InpMaxLotSize);
      double eq_mult       = GetEquityLotMultiplier();
      double scaled_lots   = (range_min + clamped_scale * (range_max - range_min)) * eq_mult;
      if(InpMaxRiskPerTradePct > 0.0 && sl_price > 0.0 && MathAbs(entry_price - sl_price) > _Point)
        {
         double cap_loss_per_lot = CalcLossPerLot(entry_price, sl_price, order_type);
         double eq = AccountInfoDouble(ACCOUNT_EQUITY);
         if(eq <= 0.0) eq = AccountInfoDouble(ACCOUNT_BALANCE);
         if(cap_loss_per_lot > 0.0 && eq > 0.0)
           {
            double max_risk_money = eq * (InpMaxRiskPerTradePct / 100.0);
            double risk_cap_lots  = max_risk_money / cap_loss_per_lot;
            if(scaled_lots > risk_cap_lots)
              {
               PrintFormat("[EA-LearningX] Risk cap applied: raw=%.2f -> cap=%.2f (SL=%.2f, maxRisk=%.1f%%)",
                           scaled_lots, risk_cap_lots, MathAbs(entry_price - sl_price), InpMaxRiskPerTradePct);
               scaled_lots = risk_cap_lots;
              }
           }
        }
      if(InpUsePartialTP)
         scaled_lots = MathMax(0.02, scaled_lots);
      return ClampLotWithMargin(scaled_lots, entry_price, order_type, true);
     }

   double sl_dist = MathAbs(entry_price - sl_price);
   if(sl_dist <= _Point)
     {
      PrintFormat("[EA-LearningX] Lot=0: sl_dist=%.5f <= _Point (entry=%.3f sl=%.3f)", sl_dist, entry_price, sl_price);
      return 0.0;
     }

   double loss_per_lot = CalcLossPerLot(entry_price, sl_price, order_type);
   if(loss_per_lot <= 0.0)
     {
      double fb_min = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
      if(fb_min <= 0.0) fb_min = 0.01;
      PrintFormat("[EA-LearningX] Tick value syncing; falling back to min_lot=%.2f", fb_min);
      return ClampLotWithMargin(fb_min, entry_price, order_type);
     }

   double equity     = AccountInfoDouble(ACCOUNT_EQUITY);
   double risk_money = equity * (InpRiskPercent / 100.0);
   double raw_lots   = risk_money / loss_per_lot;
   return ClampLotWithMargin(raw_lots, entry_price, order_type);
  }

//+------------------------------------------------------------------+
//| Action: Close all EA positions                                   |
//+------------------------------------------------------------------+
void CloseAllPositions(const string reason)
  {
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      if(g_pos.SelectByIndex(i) && g_pos.Symbol() == _Symbol && g_pos.Magic() == InpMagicNumber)
        {
         ulong ticket = g_pos.Ticket();
         if(!g_trade.PositionClose(ticket))
            PrintFormat("[EA-LearningX] Failed to close #%I64u (%s): %s", ticket, reason, g_trade.ResultRetcodeDescription());
         else
            PrintFormat("[EA-LearningX] Closed #%I64u (%s)", ticket, reason);
        }
     }
  }

//+------------------------------------------------------------------+
//| Action: Cancel all EA pending orders                             |
//+------------------------------------------------------------------+
void CancelAllPendingOrders(const string reason)
  {
   for(int i = OrdersTotal() - 1; i >= 0; i--)
     {
      if(g_ord.SelectByIndex(i) && g_ord.Symbol() == _Symbol && g_ord.Magic() == InpMagicNumber)
        {
         ulong ticket = g_ord.Ticket();
         if(!g_trade.OrderDelete(ticket))
            PrintFormat("[EA-LearningX] Failed to delete pending #%I64u (%s): %s", ticket, reason, g_trade.ResultRetcodeDescription());
         else
            PrintFormat("[EA-LearningX] Deleted pending #%I64u (%s)", ticket, reason);
        }
     }
  }

//+------------------------------------------------------------------+
//| Action: Force Break-Even on all profitable positions now         |
//+------------------------------------------------------------------+
void ForceBreakEvenNow()
  {
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double stops_dist = SymbolInfoInteger(_Symbol, SYMBOL_TRADE_STOPS_LEVEL) * _Point;

   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      if(!g_pos.SelectByIndex(i) || g_pos.Symbol() != _Symbol || g_pos.Magic() != InpMagicNumber)
         continue;

      double open_p = g_pos.PriceOpen();
      double cur_sl = g_pos.StopLoss();
      double cur_tp = g_pos.TakeProfit();

      if(g_pos.PositionType() == POSITION_TYPE_BUY)
        {
         double target_sl = NormPrice(open_p + InpPostTP1_BE_USD);
         if(bid - target_sl > stops_dist && (cur_sl == 0.0 || target_sl > cur_sl))
            g_trade.PositionModify(g_pos.Ticket(), target_sl, cur_tp);
        }
      else if(g_pos.PositionType() == POSITION_TYPE_SELL)
        {
         double target_sl = NormPrice(open_p - InpPostTP1_BE_USD);
         if(target_sl - ask > stops_dist && (cur_sl == 0.0 || target_sl < cur_sl))
            g_trade.PositionModify(g_pos.Ticket(), target_sl, cur_tp);
        }
     }
  }

//+------------------------------------------------------------------+
//| Trade Management: Automatic Break-Even & Trailing Stop           |
//+------------------------------------------------------------------+
void ManageOpenPositions()
  {
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double stops_dist = SymbolInfoInteger(_Symbol, SYMBOL_TRADE_STOPS_LEVEL) * _Point;

   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      if(!g_pos.SelectByIndex(i) || g_pos.Symbol() != _Symbol || g_pos.Magic() != InpMagicNumber)
         continue;

      ulong  ticket = g_pos.Ticket();
      double open_p = g_pos.PriceOpen();
      double cur_sl = g_pos.StopLoss();
      double cur_tp = g_pos.TakeProfit();

      // 0. Matched Triple-Barrier / Runner H-bar Timeout Close (respects 🔒 Keep / Hold lock)
      long max_hold = GetMaxHoldUntil(ticket);
      if(max_hold > 0 && !IsHeldPosition(ticket, g_pos.Comment()) && (long)TimeGMT() >= max_hold)
        {
         if(g_trade.PositionClose(ticket))
           {
            ClearTicketState(ticket);
            PrintFormat("[EA-LearningX] Runner timeout close #%I64u (deadline=%I64d)", ticket, max_hold);
           }
         continue;
        }

      // 0a. Friday Pre-Close Flatten Guard (respects Keep / Hold lock)
      if(InpFridayFlattenHourUTC >= 0 && !IsHeldPosition(ticket, g_pos.Comment()))
        {
         MqlDateTime fdt;
         TimeToStruct(TimeGMT(), fdt);
         if(fdt.day_of_week == 5 &&
            (fdt.hour > InpFridayFlattenHourUTC ||
             (fdt.hour == InpFridayFlattenHourUTC && fdt.min >= InpFridayFlattenMinUTC)))
           {
            if(g_trade.PositionClose(ticket))
              {
               ClearTicketState(ticket);
               PrintFormat("[EA-LearningX] Friday pre-close flatten #%I64u (%02d:%02d UTC)", ticket, fdt.hour, fdt.min);
              }
            continue;
           }
        }

      // 0b. Variant E: Split TP1 partial close + BE lock + slow ATR runner trail (no pre-TP1 SL choke)
      if(InpUsePartialTP)
        {
         double tp1_px     = GetTicketTP1(ticket);
         double trail_dist = GetTicketTrailDist(ticket);
         bool   tp1_done   = IsTP1Done(ticket);
         double pos_vol    = g_pos.Volume();
         double min_l      = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
         if(min_l <= 0.0) min_l = 0.01;
         double step_l     = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
         if(step_l <= 0.0) step_l = 0.01;

         if(g_pos.PositionType() == POSITION_TYPE_BUY)
           {
            if(!tp1_done && tp1_px > 0.0 && bid >= tp1_px)
              {
               if(pos_vol >= min_l * 2.0 - 1e-9)
                 {
                  double close_vol = NormalizeDouble(MathFloor((pos_vol * 0.5) / step_l) * step_l, 2);
                  close_vol = MathMax(min_l, close_vol);
                  if(g_trade.PositionClosePartial(ticket, close_vol))
                    {
                     MarkTP1Done(ticket);
                     tp1_done = true;
                     PrintFormat("[EA-LearningX] TP1 hit BUY #%I64u @ %.2f -> partial closed %.2f lot", ticket, bid, close_vol);
                    }
                 }
               else
                 {
                  MarkTP1Done(ticket);
                  tp1_done = true;
                 }

               if(tp1_done)
                 {
                  double be_sl = NormPrice(open_p + InpPostTP1_BE_USD);
                  if(bid - be_sl > stops_dist && (cur_sl == 0.0 || be_sl > cur_sl))
                    {
                     if(g_trade.PositionModify(ticket, be_sl, cur_tp))
                       {
                        cur_sl = be_sl;
                        PrintFormat("[EA-LearningX] Post-TP1 BE locked BUY #%I64u -> SL=%.2f", ticket, be_sl);
                       }
                    }
                 }
              }

            if(tp1_done && trail_dist > 0.0)
              {
               double min_be_sl = NormPrice(open_p + InpPostTP1_BE_USD);
               double trail_sl  = NormPrice(MathMax(min_be_sl, bid - trail_dist));
               if(bid - trail_sl > stops_dist && (cur_sl == 0.0 || trail_sl >= cur_sl + InpRunnerTrailStepUSD))
                 {
                  if(g_trade.PositionModify(ticket, trail_sl, cur_tp))
                     cur_sl = trail_sl;
                 }
              }
           }
         else if(g_pos.PositionType() == POSITION_TYPE_SELL)
           {
            if(!tp1_done && tp1_px > 0.0 && ask <= tp1_px)
              {
               if(pos_vol >= min_l * 2.0 - 1e-9)
                 {
                  double close_vol = NormalizeDouble(MathFloor((pos_vol * 0.5) / step_l) * step_l, 2);
                  close_vol = MathMax(min_l, close_vol);
                  if(g_trade.PositionClosePartial(ticket, close_vol))
                    {
                     MarkTP1Done(ticket);
                     tp1_done = true;
                     PrintFormat("[EA-LearningX] TP1 hit SELL #%I64u @ %.2f -> partial closed %.2f lot", ticket, ask, close_vol);
                    }
                 }
               else
                 {
                  MarkTP1Done(ticket);
                  tp1_done = true;
                 }

               if(tp1_done)
                 {
                  double be_sl = NormPrice(open_p - InpPostTP1_BE_USD);
                  if(be_sl - ask > stops_dist && (cur_sl == 0.0 || be_sl < cur_sl))
                    {
                     if(g_trade.PositionModify(ticket, be_sl, cur_tp))
                       {
                        cur_sl = be_sl;
                        PrintFormat("[EA-LearningX] Post-TP1 BE locked SELL #%I64u -> SL=%.2f", ticket, be_sl);
                       }
                    }
                 }
              }

            if(tp1_done && trail_dist > 0.0)
              {
               double max_be_sl = NormPrice(open_p - InpPostTP1_BE_USD);
               double trail_sl  = NormPrice(MathMin(max_be_sl, ask + trail_dist));
               if(trail_sl - ask > stops_dist && (cur_sl == 0.0 || trail_sl <= cur_sl - InpRunnerTrailStepUSD))
                 {
                  if(g_trade.PositionModify(ticket, trail_sl, cur_tp))
                     cur_sl = trail_sl;
                 }
              }
           }
        }

      // 0c. Pre-BE Adverse Time-Stop: cut failed impulses still underwater after InpPreBeTimeStopMin without TP1/BE
      if(InpPreBeTimeStopMin > 0 && !IsHeldPosition(ticket, g_pos.Comment()))
        {
         bool tp1_or_be = IsTP1Done(ticket) ||
                          (g_pos.PositionType() == POSITION_TYPE_BUY && cur_sl >= open_p && cur_sl > 0.0) ||
                          (g_pos.PositionType() == POSITION_TYPE_SELL && cur_sl > 0.0 && cur_sl <= open_p);
         long elapsed_sec = (long)TimeCurrent() - (long)g_pos.Time();
         bool underwater  = (g_pos.PositionType() == POSITION_TYPE_BUY) ? (bid < open_p) : (ask > open_p);
         if(!tp1_or_be && elapsed_sec >= (long)InpPreBeTimeStopMin * 60 && underwater)
           {
            if(g_trade.PositionClose(ticket))
              {
               ClearTicketState(ticket);
               PrintFormat("[EA-LearningX] Pre-BE adverse time-stop close #%I64u (elapsed=%I64ds, px=%.2f vs open=%.2f)",
                           ticket, elapsed_sec, (g_pos.PositionType() == POSITION_TYPE_BUY ? bid : ask), open_p);
              }
            continue;
           }
        }
     }

   // Clean up stale per-ticket globals for positions closed via SL/TP/manual
   string mstr = IntegerToString(InpMagicNumber) + "_";
   PruneTicketPrefixGlobals("LX_MAXH_" + mstr);
   PruneTicketPrefixGlobals("LX_TP1_" + mstr);
   PruneTicketPrefixGlobals("LX_TRL_" + mstr);
   PruneTicketPrefixGlobals("LX_TP1D_" + mstr);
  }

//+------------------------------------------------------------------+
//| Hold / Keep ticket helpers (exclude pinned positions from SAR)   |
//+------------------------------------------------------------------+
string HoldKey(const ulong ticket)
  {
   return "LX_HOLD_" + IntegerToString((long)ticket);
  }

bool IsHeldPosition(const ulong ticket, const string comment = "")
  {
   if(GlobalVariableCheck(HoldKey(ticket)))
      return true;
   if(comment != "" && StringFind(comment, "KEEP") >= 0)
      return true;
   return false;
  }

void SetHeldPosition(const ulong ticket, const bool hold)
  {
   if(ticket == 0)
      return;
   string key = HoldKey(ticket);
   if(hold)
     {
      GlobalVariableSet(key, 1.0);
      PrintFormat("[EA-LearningX] Locked position #%I64u as KEPT (ignored by SAR flips).", ticket);
     }
   else
     {
      GlobalVariableDel(key);
      PrintFormat("[EA-LearningX] Released position #%I64u back to SAR management.", ticket);
     }
  }

//+------------------------------------------------------------------+
//| Triple-Barrier H-bar max hold helpers                            |
//+------------------------------------------------------------------+
string MaxHoldKey(const ulong ticket)
  {
   return "LX_MAXH_" + IntegerToString(InpMagicNumber) + "_" + IntegerToString((long)ticket);
  }

long GetMaxHoldUntil(const ulong ticket)
  {
   string key = MaxHoldKey(ticket);
   if(!GlobalVariableCheck(key))
      return 0;
   return (long)MathRound(GlobalVariableGet(key));
  }

void SetMaxHoldUntil(const ulong ticket, const long until_unix)
  {
   if(ticket == 0 || until_unix <= 0)
      return;
   GlobalVariableSet(MaxHoldKey(ticket), (double)until_unix);
  }

void ClearMaxHoldUntil(const ulong ticket)
  {
   string key = MaxHoldKey(ticket);
   if(GlobalVariableCheck(key))
      GlobalVariableDel(key);
  }

//+------------------------------------------------------------------+
//| Variant E per-ticket TP1 & runner trail global helpers           |
//+------------------------------------------------------------------+
string TP1Key(const ulong ticket)     { return "LX_TP1_"  + IntegerToString(InpMagicNumber) + "_" + IntegerToString((long)ticket); }
string TrailKey(const ulong ticket)   { return "LX_TRL_"  + IntegerToString(InpMagicNumber) + "_" + IntegerToString((long)ticket); }
string TP1DoneKey(const ulong ticket) { return "LX_TP1D_" + IntegerToString(InpMagicNumber) + "_" + IntegerToString((long)ticket); }

void SetTicketVariantE(const ulong ticket, const double tp1_price, const double trail_dist)
  {
   if(ticket == 0) return;
   if(tp1_price > 0.0)
      GlobalVariableSet(TP1Key(ticket), NormPrice(tp1_price));
   if(trail_dist > 0.0)
      GlobalVariableSet(TrailKey(ticket), trail_dist);
  }

double GetTicketTP1(const ulong ticket)
  {
   string k = TP1Key(ticket);
   return GlobalVariableCheck(k) ? GlobalVariableGet(k) : 0.0;
  }

double GetTicketTrailDist(const ulong ticket)
  {
   string k = TrailKey(ticket);
   return GlobalVariableCheck(k) ? GlobalVariableGet(k) : 0.0;
  }

bool IsTP1Done(const ulong ticket)
  {
   return GlobalVariableCheck(TP1DoneKey(ticket));
  }

void MarkTP1Done(const ulong ticket)
  {
   if(ticket > 0)
      GlobalVariableSet(TP1DoneKey(ticket), 1.0);
  }

void ClearTicketState(const ulong ticket)
  {
   ClearMaxHoldUntil(ticket);
   string k1 = TP1Key(ticket);     if(GlobalVariableCheck(k1)) GlobalVariableDel(k1);
   string k2 = TrailKey(ticket);   if(GlobalVariableCheck(k2)) GlobalVariableDel(k2);
   string k3 = TP1DoneKey(ticket); if(GlobalVariableCheck(k3)) GlobalVariableDel(k3);
  }

void PruneTicketPrefixGlobals(const string prefix)
  {
   int prefix_len = StringLen(prefix);
   for(int gv_i = GlobalVariablesTotal() - 1; gv_i >= 0; gv_i--)
     {
      string gv_name = GlobalVariableName(gv_i);
      if(StringFind(gv_name, prefix) == 0)
        {
         ulong gv_ticket = (ulong)StringToInteger(StringSubstr(gv_name, prefix_len));
         if(gv_ticket == 0 || !PositionSelectByTicket(gv_ticket))
            GlobalVariableDel(gv_name);
        }
     }
  }

//+------------------------------------------------------------------+
//| Persistent signal dedup & unheld position helpers                |
//+------------------------------------------------------------------+
string LastSigTsKey()
  {
   return "LX_LASTSIG_TS_" + IntegerToString(InpMagicNumber);
  }

long GetLastExecutedSigTs()
  {
   string key = LastSigTsKey();
   if(!GlobalVariableCheck(key))
      return 0;
   return (long)MathRound(GlobalVariableGet(key));
  }

void SetLastExecutedSigTs(const long gen_at_unix)
  {
   if(gen_at_unix <= 0)
      return;
   GlobalVariableSet(LastSigTsKey(), (double)gen_at_unix);
  }

bool IsPositionBreakEvenLocked(const ENUM_POSITION_TYPE pos_type, const double open_p, const double cur_sl)
  {
   if(cur_sl <= 0.0)
      return false;
   if(pos_type == POSITION_TYPE_BUY)
      return (cur_sl >= open_p);
   if(pos_type == POSITION_TYPE_SELL)
      return (cur_sl <= open_p);
   return false;
  }

int CountUnheldOpenPositions()
  {
   int count = 0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      if(g_pos.SelectByIndex(i) && g_pos.Symbol() == _Symbol && g_pos.Magic() == InpMagicNumber)
        {
         if(!IsHeldPosition(g_pos.Ticket(), g_pos.Comment()))
            count++;
        }
     }
   return count;
  }

int CountAtRiskUnheldPositions()
  {
   int count = 0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      if(g_pos.SelectByIndex(i) && g_pos.Symbol() == _Symbol && g_pos.Magic() == InpMagicNumber)
        {
         if(!IsHeldPosition(g_pos.Ticket(), g_pos.Comment()) &&
            (!IsPositionBreakEvenLocked(g_pos.PositionType(), g_pos.PriceOpen(), g_pos.StopLoss()) ||
             (InpUsePartialTP && !IsTP1Done(g_pos.Ticket()))))
            count++;
        }
     }
   return count;
  }

bool HasOppositeUnheldPosition(const bool is_buy)
  {
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      if(g_pos.SelectByIndex(i) && g_pos.Symbol() == _Symbol && g_pos.Magic() == InpMagicNumber)
        {
         if(IsHeldPosition(g_pos.Ticket(), g_pos.Comment()))
            continue;
         if(is_buy && g_pos.PositionType() == POSITION_TYPE_SELL)
            return true;
         if(!is_buy && g_pos.PositionType() == POSITION_TYPE_BUY)
            return true;
        }
     }
   return false;
  }

bool HasOpenPositionWithComment(const string target_comment)
  {
   if(target_comment == "")
      return false;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      if(g_pos.SelectByIndex(i) && g_pos.Symbol() == _Symbol && g_pos.Magic() == InpMagicNumber)
        {
         if(g_pos.Comment() == target_comment)
            return true;
        }
     }
   return false;
  }

bool IsPendingOrderType(const ENUM_ORDER_TYPE t)
  {
   return (t == ORDER_TYPE_BUY_LIMIT || t == ORDER_TYPE_SELL_LIMIT ||
           t == ORDER_TYPE_BUY_STOP  || t == ORDER_TYPE_SELL_STOP);
  }

void CountEaOrders(int &active_open, int &pending_ord, int &held_open)
  {
   active_open = 0;
   pending_ord = 0;
   held_open   = 0;

   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      if(!g_pos.SelectByIndex(i) || g_pos.Symbol() != _Symbol || g_pos.Magic() != InpMagicNumber)
         continue;
      if(IsHeldPosition(g_pos.Ticket(), g_pos.Comment()))
         held_open++;
      else
         active_open++;
     }

   for(int i = OrdersTotal() - 1; i >= 0; i--)
     {
      if(g_ord.SelectByIndex(i) && g_ord.Symbol() == _Symbol && g_ord.Magic() == InpMagicNumber && IsPendingOrderType(g_ord.OrderType()))
         pending_ord++;
     }
  }

//+------------------------------------------------------------------+
//| Process remote Telegram commands from ea_command.json            |
//+------------------------------------------------------------------+
void ProcessCommands()
  {
   string json;
   if(!ReadCommonUtf8File(g_command_path, json))
      return;

   string cmd_id, action;
   if(!JsonGetString(json, "command_id", cmd_id) || cmd_id == "")
      return;

   double cmd_hash = HashCommandId(cmd_id);
   if(cmd_id == g_last_command_id || (g_last_cmd_hash > 0.0 && cmd_hash == g_last_cmd_hash))
     {
      g_last_command_id = cmd_id;
      return;
     }

   JsonGetString(json, "action", action, "");
   long issued_at = 0;
   long cmd_ticket = 0;
   JsonGetLong(json, "issued_at_unix", issued_at, 0);
   JsonGetLong(json, "ticket", cmd_ticket, 0);

   if(issued_at > 0 && g_last_cmd_ts > 0 && issued_at < g_last_cmd_ts)
     {
      g_last_command_id = cmd_id;
      g_last_cmd_hash   = cmd_hash;
      SaveControlState();
      return;
     }

   // Ignore stale commands older than 5 minutes
   if(issued_at > 0 && (long)TimeGMT() - issued_at > 300)
     {
      g_last_command_id = cmd_id;
      g_last_cmd_hash   = cmd_hash;
      if(issued_at > g_last_cmd_ts)
         g_last_cmd_ts = issued_at;
      SaveControlState();
      return;
     }

   g_last_command_id = cmd_id;
   g_last_cmd_hash   = cmd_hash;
   if(issued_at > g_last_cmd_ts)
      g_last_cmd_ts = issued_at;
   SaveControlState();
   PrintFormat("[EA-LearningX] Executing remote command: %s (id=%s, ticket=%I64d)", action, cmd_id, cmd_ticket);

   if(action == "CLOSE_ALL")
      CloseAllPositions("Telegram CLOSE_ALL");
   else if(action == "CANCEL_PENDING")
      CancelAllPendingOrders("Telegram CANCEL_PENDING");
   else if(action == "MOVE_BE_NOW")
      ForceBreakEvenNow();
   else if(action == "PAUSE")
     {
      g_paused_by_user = true;
      SaveControlState();
     }
   else if(action == "RESUME")
     {
      g_paused_by_user = false;
      SaveControlState();
     }
   else if(action == "UNLOCK_HALT")
     {
      g_daily_halt = false;
      g_daily_start_eq = AccountInfoDouble(ACCOUNT_EQUITY);
      g_daily_peak_bal = AccountInfoDouble(ACCOUNT_BALANCE);
      SaveDailyRiskState();
      Print("[EA-LearningX] Daily loss halt explicitly unlocked via Telegram.");
     }
   else if(action == "HOLD_TICKET" && cmd_ticket > 0)
      SetHeldPosition((ulong)cmd_ticket, true);
   else if(action == "UNHOLD_TICKET" && cmd_ticket > 0)
      SetHeldPosition((ulong)cmd_ticket, false);

   ExportEaState(true);
   UpdateChartComment();
  }

//+------------------------------------------------------------------+
//| Process AI signal from ai_signal.json                            |
//+------------------------------------------------------------------+
void ProcessAiSignal()
  {
   string json;
   if(!ReadCommonUtf8File(g_signal_path, json))
      return;

   string sig_id;
   if(!JsonGetString(json, "signal_id", sig_id) || sig_id == "")
      return;

   // Always refresh display metadata & blackout window
   JsonGetString(json, "bias", g_ai_bias, "NEUTRAL");
   JsonGetString(json, "reason", g_ai_reason, "");
   JsonGetLong(json, "blackout_until_unix", g_blackout_until, 0);

   if(sig_id == g_last_signal_id)
      return;

   if(!TerminalInfoInteger(TERMINAL_CONNECTED))
      return;

   string intent;
   bool trade_allowed = false;
   long gen_at = 0;
   long expires_at = 0;
   long max_hold_until = 0;
   double limit_price = 0.0, sl_price = 0.0, tp_price = 0.0, tp1_price = 0.0, trail_atr_usd = 0.0, lot_scale = -1.0, risk_lot_override = 0.0;

   JsonGetString(json, "order_intent", intent, "NONE");
   JsonGetBool(json, "trade_allowed", trade_allowed, false);
   JsonGetLong(json, "generated_at_unix", gen_at, 0);
   JsonGetLong(json, "expires_at_unix", expires_at, 0);
   JsonGetLong(json, "max_hold_until_unix", max_hold_until, 0);
   JsonGetDouble(json, "limit_price", limit_price, 0.0);
   JsonGetDouble(json, "sl_price", sl_price, 0.0);
   JsonGetDouble(json, "tp_price", tp_price, 0.0);
   JsonGetDouble(json, "tp1_price", tp1_price, 0.0);
   JsonGetDouble(json, "trail_atr_usd", trail_atr_usd, 0.0);
   JsonGetDouble(json, "lot_scale", lot_scale, -1.0);
   JsonGetDouble(json, "risk_lot_override", risk_lot_override, 0.0);

   if(gen_at > 0 && gen_at <= GetLastExecutedSigTs())
     {
      g_last_signal_id = sig_id;
      return;
     }

   // Mark consumed immediately so a rejected signal is never retried endlessly
   g_last_signal_id = sig_id;

   // Optional opposite-bias close
   if(InpCloseOnOppositeBias && (g_ai_bias == "BULLISH" || g_ai_bias == "BEARISH"))
     {
      for(int i = PositionsTotal() - 1; i >= 0; i--)
        {
         if(!g_pos.SelectByIndex(i) || g_pos.Symbol() != _Symbol || g_pos.Magic() != InpMagicNumber)
            continue;
         if((g_pos.PositionType() == POSITION_TYPE_BUY && g_ai_bias == "BEARISH") ||
            (g_pos.PositionType() == POSITION_TYPE_SELL && g_ai_bias == "BULLISH"))
           {
            g_trade.PositionClose(g_pos.Ticket());
           }
        }
     }

   if(!trade_allowed || intent == "NONE")
      return;

   long now_utc = (long)TimeGMT();
   if(expires_at > 0 && now_utc > expires_at)
     {
      PrintFormat("[EA-LearningX] Signal %s expired before execution.", sig_id);
      return;
     }

   if(g_paused_by_user || g_daily_halt)
     {
      PrintFormat("[EA-LearningX] Signal %s blocked (paused=%s, daily_halt=%s).",
                  sig_id, g_paused_by_user ? "true" : "false", g_daily_halt ? "true" : "false");
      return;
     }

   if(g_blackout_until > now_utc)
     {
      PrintFormat("[EA-LearningX] Signal %s blocked by Exness HMR/News blackout.", sig_id);
      return;
     }

   if(!TerminalInfoInteger(TERMINAL_TRADE_ALLOWED) || !MQLInfoInteger(MQL_TRADE_ALLOWED))
     {
      Print("[EA-LearningX] Algo trading disabled in MT5 terminal.");
      return;
     }

   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double spread = ask - bid;
   if(spread > InpMaxSpreadUSD)
     {
      PrintFormat("[EA-LearningX] Signal %s skipped: spread %.2f > MaxSpread %.2f", sig_id, spread, InpMaxSpreadUSD);
      return;
     }

   int open_pos = 0, pending_ord = 0;
   CountMyOrders(open_pos, pending_ord);

   double stops_dist = SymbolInfoInteger(_Symbol, SYMBOL_TRADE_STOPS_LEVEL) * _Point;
   string sig_tail = (StringLen(sig_id) > 14) ? StringSubstr(sig_id, StringLen(sig_id) - 14, 14) : sig_id;
   string comment = "LX_" + sig_tail;

   if(intent == "MARKET_BUY" || intent == "MARKET_SELL")
     {
      bool is_buy = (intent == "MARKET_BUY");
      int unheld_pos = CountUnheldOpenPositions();
      if(unheld_pos >= InpMaxOpenPositions)
        {
         Print("[EA-LearningX] Max open unheld positions reached.");
         return;
        }
      if(CountAtRiskUnheldPositions() > 0)
        {
         Print("[EA-LearningX] Existing unheld position still at risk (pre-BE); pyramid layer blocked.");
         return;
        }
      if(HasOppositeUnheldPosition(is_buy))
        {
         Print("[EA-LearningX] Pyramid direction mismatch with open unheld position; blocked.");
         return;
        }
      if(HasOpenPositionWithComment(comment))
        {
         PrintFormat("[EA-LearningX] Duplicate signal guard: position with comment %s already open.", comment);
         return;
        }

      double entry = is_buy ? ask : bid;
      if(InpMaxEntryDriftUSD > 0.0 && limit_price > 0.0 && MathAbs(entry - limit_price) > InpMaxEntryDriftUSD)
        {
         PrintFormat("[EA-LearningX] Signal %s skipped: entry drift $%.2f > MaxDrift $%.2f (live=%.2f vs sig=%.2f)",
                     sig_id, MathAbs(entry - limit_price), InpMaxEntryDriftUSD, entry, limit_price);
         return;
        }
      double ref_px = (limit_price > 0.0) ? limit_price : entry;
      double sl_dist = (sl_price > 0.0) ? MathAbs(ref_px - sl_price) : InpFallbackSL_USD;
      double tp_dist = (tp_price > 0.0) ? MathAbs(tp_price - ref_px) : InpFallbackTP_USD;
      double tp1_dist = (tp1_price > 0.0) ? MathAbs(tp1_price - ref_px) : 0.0;

      sl_price = NormPrice(is_buy ? (entry - sl_dist) : (entry + sl_dist));
      tp_price = NormPrice(is_buy ? (entry + tp_dist) : (entry - tp_dist));
      if(tp1_dist > _Point)
         tp1_price = NormPrice(is_buy ? (entry + tp1_dist) : (entry - tp1_dist));

      // Validate SL/TP side
      if(is_buy && (sl_price >= entry - stops_dist || tp_price <= entry + stops_dist))
        {
         PrintFormat("[EA-LearningX] Invalid BUY SL/TP (entry=%.2f sl=%.2f tp=%.2f)", entry, sl_price, tp_price);
         return;
        }
      if(!is_buy && (sl_price <= entry + stops_dist || tp_price >= entry - stops_dist))
        {
         PrintFormat("[EA-LearningX] Invalid SELL SL/TP (entry=%.2f sl=%.2f tp=%.2f)", entry, sl_price, tp_price);
         return;
        }

      ENUM_ORDER_TYPE otype = is_buy ? ORDER_TYPE_BUY : ORDER_TYPE_SELL;
      double lots = (risk_lot_override > 0.0)
                    ? ClampLotWithMargin(risk_lot_override, entry, otype, true)
                    : CalculateLotSize(entry, sl_price, otype, lot_scale);
      if(lots <= 0.0)
        {
         Print("[EA-LearningX] Lot calculation returned 0 (check margin/SL).");
         return;
        }

      bool ok = is_buy ? g_trade.Buy(lots, _Symbol, entry, sl_price, tp_price, comment)
                       : g_trade.Sell(lots, _Symbol, entry, sl_price, tp_price, comment);
      if(!ok)
         PrintFormat("[EA-LearningX] %s failed: %s", intent, g_trade.ResultRetcodeDescription());
      else
        {
         if(gen_at > 0)
            SetLastExecutedSigTs(gen_at);
         double fill_px = (g_trade.ResultPrice() > 0.0) ? g_trade.ResultPrice() : entry;
         double fill_tp1 = (tp1_dist > _Point)
                           ? NormPrice(is_buy ? (fill_px + tp1_dist) : (fill_px - tp1_dist))
                           : tp1_price;
         PrintFormat("[EA-LearningX] %s executed: fill=%.2f lots=%.2f sl=%.2f tp1=%.2f tp2=%.2f trail=%.2f max_hold=%I64d",
                     intent, fill_px, lots, sl_price, fill_tp1, tp_price, trail_atr_usd, max_hold_until);
         ulong opened_ticket = g_trade.ResultOrder();
         if(opened_ticket > 0 && PositionSelectByTicket(opened_ticket))
           {
            if(max_hold_until > 0) SetMaxHoldUntil(opened_ticket, max_hold_until);
            SetTicketVariantE(opened_ticket, fill_tp1, trail_atr_usd);
           }
         else
           {
            for(int pi = PositionsTotal() - 1; pi >= 0; pi--)
              {
               if(g_pos.SelectByIndex(pi) && g_pos.Symbol() == _Symbol && g_pos.Magic() == InpMagicNumber && g_pos.Comment() == comment)
                 {
                  ulong pt = g_pos.Ticket();
                  if(max_hold_until > 0 && GetMaxHoldUntil(pt) == 0) SetMaxHoldUntil(pt, max_hold_until);
                  if(GetTicketTP1(pt) == 0.0) SetTicketVariantE(pt, fill_tp1, trail_atr_usd);
                 }
              }
           }
         ExportEaState(true);
         UpdateChartComment();
        }
     }
   else if(intent == "BUY_LIMIT" || intent == "SELL_LIMIT")
     {
      if(pending_ord >= InpMaxPendingOrders || (open_pos + pending_ord) >= (InpMaxOpenPositions + InpMaxPendingOrders))
        {
         Print("[EA-LearningX] Max pending orders reached.");
         return;
        }

      bool is_buy_limit = (intent == "BUY_LIMIT");
      limit_price = NormPrice(limit_price);

      if(is_buy_limit && (limit_price <= 0.0 || limit_price >= ask - stops_dist))
        {
         PrintFormat("[EA-LearningX] Invalid BUY_LIMIT price %.2f (ask=%.2f)", limit_price, ask);
         return;
        }
      if(!is_buy_limit && (limit_price <= 0.0 || limit_price <= bid + stops_dist))
        {
         PrintFormat("[EA-LearningX] Invalid SELL_LIMIT price %.2f (bid=%.2f)", limit_price, bid);
         return;
        }

      if(sl_price <= 0.0)
         sl_price = is_buy_limit ? (limit_price - InpFallbackSL_USD) : (limit_price + InpFallbackSL_USD);
      if(tp_price <= 0.0)
         tp_price = is_buy_limit ? (limit_price + InpFallbackTP_USD) : (limit_price - InpFallbackTP_USD);

      sl_price = NormPrice(sl_price);
      tp_price = NormPrice(tp_price);

      if(is_buy_limit && (sl_price >= limit_price - stops_dist || tp_price <= limit_price + stops_dist))
        {
         PrintFormat("[EA-LearningX] Invalid BUY_LIMIT SL/TP (limit=%.2f sl=%.2f tp=%.2f)", limit_price, sl_price, tp_price);
         return;
        }
      if(!is_buy_limit && (sl_price <= limit_price + stops_dist || tp_price >= limit_price - stops_dist))
        {
         PrintFormat("[EA-LearningX] Invalid SELL_LIMIT SL/TP (limit=%.2f sl=%.2f tp=%.2f)", limit_price, sl_price, tp_price);
         return;
        }

      ENUM_ORDER_TYPE otype = is_buy_limit ? ORDER_TYPE_BUY_LIMIT : ORDER_TYPE_SELL_LIMIT;
      double lots = CalculateLotSize(limit_price, sl_price, otype, lot_scale);
      if(lots <= 0.0)
        {
         Print("[EA-LearningX] Lot calculation returned 0 for pending order.");
         return;
        }

      datetime exp_time = (expires_at > now_utc) ? (datetime)(TimeCurrent() + MathMax(60L, expires_at - now_utc)) : 0;
      ENUM_ORDER_TYPE_TIME exp_type = (exp_time > 0) ? ORDER_TIME_SPECIFIED : ORDER_TIME_GTC;

      bool ok = is_buy_limit
         ? g_trade.BuyLimit(lots, limit_price, _Symbol, sl_price, tp_price, exp_type, exp_time, comment)
         : g_trade.SellLimit(lots, limit_price, _Symbol, sl_price, tp_price, exp_type, exp_time, comment);

      if(!ok)
         PrintFormat("[EA-LearningX] %s failed: %s", intent, g_trade.ResultRetcodeDescription());
      else
        {
         PrintFormat("[EA-LearningX] %s placed @ %.2f lots=%.2f sl=%.2f tp=%.2f", intent, limit_price, lots, sl_price, tp_price);
         ExportEaState(false);
         UpdateChartComment();
        }
     }
  }

//+------------------------------------------------------------------+
//| Helper: Serialize last 20 closed positions (7d, magic EA or 0)   |
//+------------------------------------------------------------------+
string BuildClosedDealsJson()
  {
   datetime to_t   = TimeCurrent();
   datetime from_t = to_t - 7 * 86400;
   if(!HistorySelect(from_t, to_t))
      return "[]";

   long   pos_ids[];
   string pos_sides[];
   double pos_vols[];
   double pos_prices[];
   double pos_pnls[];
   long   pos_times[];
   int    pos_count = 0;

   int total = HistoryDealsTotal();
   for(int i = total - 1; i >= 0; i--)
     {
      ulong deal_t = HistoryDealGetTicket(i);
      if(deal_t == 0)
         continue;
      if(HistoryDealGetString(deal_t, DEAL_SYMBOL) != _Symbol)
         continue;
      long d_magic = HistoryDealGetInteger(deal_t, DEAL_MAGIC);
      if(d_magic != InpMagicNumber && d_magic != 0)
         continue;
      long entry_mode = HistoryDealGetInteger(deal_t, DEAL_ENTRY);
      if(entry_mode != DEAL_ENTRY_OUT && entry_mode != DEAL_ENTRY_INOUT)
         continue;

      long pos_id = HistoryDealGetInteger(deal_t, DEAL_POSITION_ID);
      if(pos_id <= 0)
         continue;

      long   dtype     = HistoryDealGetInteger(deal_t, DEAL_TYPE);
      string orig_side = (dtype == DEAL_TYPE_SELL) ? "BUY" : "SELL";
      double vol       = HistoryDealGetDouble(deal_t, DEAL_VOLUME);
      double px        = HistoryDealGetDouble(deal_t, DEAL_PRICE);
      long   dtime     = HistoryDealGetInteger(deal_t, DEAL_TIME);
      double net_pnl   = HistoryDealGetDouble(deal_t, DEAL_PROFIT)
                       + HistoryDealGetDouble(deal_t, DEAL_SWAP)
                       + HistoryDealGetDouble(deal_t, DEAL_COMMISSION);

      int found = -1;
      for(int k = 0; k < pos_count; k++)
        {
         if(pos_ids[k] == pos_id)
           {
            found = k;
            break;
           }
        }
      if(found >= 0)
        {
         pos_vols[found] += vol;
         pos_pnls[found] += net_pnl;
         if(dtime > pos_times[found])
           {
            pos_times[found]  = dtime;
            pos_prices[found] = px;
           }
        }
      else if(pos_count < 20)
        {
         int idx = pos_count;
         pos_count++;
         ArrayResize(pos_ids, pos_count);
         ArrayResize(pos_sides, pos_count);
         ArrayResize(pos_vols, pos_count);
         ArrayResize(pos_prices, pos_count);
         ArrayResize(pos_pnls, pos_count);
         ArrayResize(pos_times, pos_count);
         pos_ids[idx]    = pos_id;
         pos_sides[idx]  = orig_side;
         pos_vols[idx]   = vol;
         pos_prices[idx] = px;
         pos_pnls[idx]   = net_pnl;
         pos_times[idx]  = dtime;
        }
     }

   string out = "[";
   for(int k = 0; k < pos_count; k++)
     {
      if(k > 0)
         out += ",";
      out += StringFormat(
         "{\"pos_id\":%I64d,\"side\":\"%s\",\"volume\":%.2f,\"close_price\":%.2f,\"net_pnl\":%.2f,\"closed_at\":%I64d}",
         pos_ids[k], pos_sides[k], pos_vols[k], pos_prices[k], pos_pnls[k], pos_times[k]
      );
     }
   out += "]";
   return out;
  }

//+------------------------------------------------------------------+
//| Export live EA & Account State to ea_state.json                  |
//+------------------------------------------------------------------+
void ExportEaState(const bool force_deals = false)
  {
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double eq  = AccountInfoDouble(ACCOUNT_EQUITY);
   double bal = AccountInfoDouble(ACCOUNT_BALANCE);
   double daily_pnl = (g_daily_start_eq > 0.0) ? (eq - g_daily_start_eq) : 0.0;

   string pos_json = "[";
   bool first_pos = true;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      if(!g_pos.SelectByIndex(i) || g_pos.Symbol() != _Symbol || g_pos.Magic() != InpMagicNumber)
         continue;
      if(!first_pos) pos_json += ",";
      first_pos = false;

      string ptype = (g_pos.PositionType() == POSITION_TYPE_BUY) ? "BUY" : "SELL";
      bool be_done  = IsPositionBreakEvenLocked(g_pos.PositionType(), g_pos.PriceOpen(), g_pos.StopLoss());
      bool tp1_done = IsTP1Done(g_pos.Ticket());

      bool is_held = IsHeldPosition(g_pos.Ticket(), g_pos.Comment());
      pos_json += StringFormat(
         "{\"ticket\":%I64u,\"type\":\"%s\",\"volume\":%.2f,\"open_price\":%.2f,\"sl\":%.2f,\"tp\":%.2f,\"profit\":%.2f,\"be_applied\":%s,\"tp1_done\":%s,\"held\":%s,\"comment\":\"%s\"}",
         g_pos.Ticket(), ptype, g_pos.Volume(), g_pos.PriceOpen(),
         g_pos.StopLoss(), g_pos.TakeProfit(), g_pos.Profit() + g_pos.Swap(),
         be_done ? "true" : "false",
         tp1_done ? "true" : "false",
         is_held ? "true" : "false",
         JsonEscape(g_pos.Comment())
      );
     }
   pos_json += "]";

   string ord_json = "[";
   bool first_ord = true;
   for(int i = OrdersTotal() - 1; i >= 0; i--)
     {
      if(!g_ord.SelectByIndex(i) || g_ord.Symbol() != _Symbol || g_ord.Magic() != InpMagicNumber)
         continue;
      if(!first_ord) ord_json += ",";
      first_ord = false;

      ord_json += StringFormat(
         "{\"ticket\":%I64u,\"type\":\"%s\",\"volume\":%.2f,\"price\":%.2f,\"sl\":%.2f,\"tp\":%.2f}",
         g_ord.Ticket(), EnumToString(g_ord.OrderType()), g_ord.VolumeInitial(),
         g_ord.PriceOpen(), g_ord.StopLoss(), g_ord.TakeProfit()
      );
     }
   ord_json += "]";

   long now_utc = (long)TimeGMT();
   bool hmr_active = (g_blackout_until > now_utc);
   string acct_ccy = AccountInfoString(ACCOUNT_CURRENCY);
   if(acct_ccy == "")
      acct_ccy = "USD";

   string json = StringFormat(
      "{"
      "\"updated_at_unix\":%I64d,"
      "\"symbol\":\"%s\","
      "\"digits\":%d,"
      "\"bid\":%.2f,"
      "\"ask\":%.2f,"
      "\"spread_usd\":%.2f,"
      "\"currency\":\"%s\","
      "\"balance\":%.2f,"
      "\"equity\":%.2f,"
      "\"free_margin\":%.2f,"
      "\"daily_pnl_usd\":%.2f,"
      "\"paused\":%s,"
      "\"daily_halt\":%s,"
      "\"hmr_blackout\":%s,"
      "\"last_signal_id\":\"%s\","
      "\"last_command_id\":\"%s\","
      "\"positions\":%s,"
      "\"pending_orders\":%s,"
      "\"closed_deals\":%s"
      "}",
      now_utc, JsonEscape(_Symbol), (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS),
      bid, ask, ask - bid, JsonEscape(acct_ccy), bal, eq, AccountInfoDouble(ACCOUNT_MARGIN_FREE),
      daily_pnl,
      g_paused_by_user ? "true" : "false",
      g_daily_halt ? "true" : "false",
      hmr_active ? "true" : "false",
      JsonEscape(g_last_signal_id),
      JsonEscape(g_last_command_id),
      pos_json, ord_json,
      GetClosedDealsJsonCached(now_utc, PositionsTotal(), force_deals)
   );

   WriteCommonUtf8File(g_state_path, json);
  }

string GetClosedDealsJsonCached(const long now_utc, const int cur_pos_total, const bool force_deals)
  {
   if(force_deals || cur_pos_total != g_last_deals_pos_count || (now_utc - g_last_deals_refresh_utc) >= 30)
     {
      g_cached_closed_deals_json = BuildClosedDealsJson();
      g_last_deals_pos_count     = cur_pos_total;
      g_last_deals_refresh_utc   = now_utc;
     }
   return g_cached_closed_deals_json;
  }

//+------------------------------------------------------------------+
//| Helper: Serialize closed candles for a timeframe                 |
//+------------------------------------------------------------------+
string BuildBarsJson(const ENUM_TIMEFRAMES tf, const int count)
  {
   MqlRates rates[];
   ArraySetAsSeries(rates, true);
   int copied = CopyRates(_Symbol, tf, 1, count, rates);
   if(copied <= 0)
      return "[]";

   string out = "[";
   // Output oldest -> newest
   for(int i = copied - 1; i >= 0; i--)
     {
      if(i < copied - 1) out += ",";
      out += StringFormat(
         "{\"t\":%I64d,\"o\":%.2f,\"h\":%.2f,\"l\":%.2f,\"c\":%.2f,\"v\":%I64d}",
         (long)rates[i].time, rates[i].open, rates[i].high, rates[i].low, rates[i].close, rates[i].tick_volume
      );
     }
   out += "]";
   return out;
  }

//+------------------------------------------------------------------+
//| Export H4/H1/M15 market context to market_context.json           |
//+------------------------------------------------------------------+
void ExportMarketContext(const bool force = false)
  {
   datetime m15_bar = iTime(_Symbol, PERIOD_M15, 0);
   if(!force && m15_bar == g_last_context_bar)
      return;
   g_last_context_bar = m15_bar;

   double atr_h1_val = 0.0;
   int atr_handle = iATR(_Symbol, PERIOD_H1, 14);
   if(atr_handle != INVALID_HANDLE)
     {
      double buf[];
      if(CopyBuffer(atr_handle, 0, 1, 1, buf) > 0)
         atr_h1_val = buf[0];
      IndicatorRelease(atr_handle);
     }

   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);

   string json = StringFormat(
      "{"
      "\"updated_at_unix\":%I64d,"
      "\"symbol\":\"%s\","
      "\"bid\":%.2f,"
      "\"ask\":%.2f,"
      "\"spread_usd\":%.2f,"
      "\"atr_h1_14\":%.2f,"
      "\"h4_bars\":%s,"
      "\"h1_bars\":%s,"
      "\"m15_bars\":%s"
      "}",
      (long)TimeGMT(), JsonEscape(_Symbol), bid, ask, ask - bid, atr_h1_val,
      BuildBarsJson(PERIOD_H4, 40),
      BuildBarsJson(PERIOD_H1, 60),
      BuildBarsJson(PERIOD_M15, 80)
   );

   WriteCommonUtf8File(g_context_path, json);
  }

//+------------------------------------------------------------------+
//| Render concise chart status                                      |
//+------------------------------------------------------------------+
void UpdateChartComment()
  {
   int active_open = 0, pending_ord = 0, held_pos = 0;
   CountEaOrders(active_open, pending_ord, held_pos);
   double eq  = AccountInfoDouble(ACCOUNT_EQUITY);
   double pnl = (g_daily_start_eq > 0.0) ? (eq - g_daily_start_eq) : 0.0;
   long now_utc = (long)TimeGMT();
   bool hmr = (g_blackout_until > now_utc);

   string status = g_daily_halt ? "HALTED (DAILY LOSS)"
                 : (g_paused_by_user ? "PAUSED"
                 : (hmr ? "HMR/NEWS BLACKOUT" : "ACTIVE (ML Variant E)"));

   string acct_ccy = AccountInfoString(ACCOUNT_CURRENCY);
   if(acct_ccy == "") acct_ccy = "USD";
   Comment(StringFormat(
      "=== EA-LearningX (%s) ===\n"
      "Status: %s | AI Bias: %s | Currency: %s\n"
      "Equity: %.2f %s | Daily PnL: %+.2f %s | Spread: $%.2f\n"
      "Open (ML): %d | Kept (Hold): %d | Pending: %d | Scale: %.2fx\n"
      "Note: %s",
      _Symbol, status, g_ai_bias, acct_ccy, eq, acct_ccy, pnl, acct_ccy,
      SymbolInfoDouble(_Symbol, SYMBOL_ASK) - SymbolInfoDouble(_Symbol, SYMBOL_BID),
      active_open, held_pos, pending_ord, GetEquityLotMultiplier(), g_ai_reason
   ));
  }

//+------------------------------------------------------------------+
//| Initialization                                                   |
//+------------------------------------------------------------------+
int OnInit()
  {
   FolderCreate(InpBridgeFolder, FILE_COMMON);
   g_signal_path  = InpBridgeFolder + "\\ai_signal.json";
   g_command_path = InpBridgeFolder + "\\ea_command.json";
   g_state_path   = InpBridgeFolder + "\\ea_state.json";
   g_context_path = InpBridgeFolder + "\\market_context.json";

   g_trade.SetExpertMagicNumber(InpMagicNumber);
   g_trade.SetDeviationInPoints(30);
   ConfigureFillingMode();

   LoadControlState();
   LoadDailyRiskState();
   UpdateDailyRiskState();
   ExportMarketContext(true);
   ExportEaState(true);
   UpdateChartComment();

   EventSetTimer(MathMax(1, InpTimerSeconds));
   PrintFormat("[EA-LearningX] Initialized on %s (Magic=%I64d, Variant E + B2)", _Symbol, InpMagicNumber);
   return(INIT_SUCCEEDED);
  }

//+------------------------------------------------------------------+
//| Deinitialization                                                 |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
  {
   EventKillTimer();
   Comment("");
  }

//+------------------------------------------------------------------+
//| Tick handler: Variant E + immediate Telegram reaction            |
//+------------------------------------------------------------------+
void OnTick()
  {
   UpdateDailyRiskState();
   ulong now_ms = GetTickCount64();
   if(now_ms - g_last_bridge_poll_ms >= 200)
     {
      g_last_bridge_poll_ms = now_ms;
      ProcessCommands();
      ProcessAiSignal();
     }
   ManageOpenPositions();
   ExportMarketContext(false);
  }

//+------------------------------------------------------------------+
//| Timer handler: keeps bridge & chart responsive                   |
//+------------------------------------------------------------------+
void OnTimer()
  {
   UpdateDailyRiskState();
   g_last_bridge_poll_ms = GetTickCount64();
   ProcessCommands();
   ProcessAiSignal();
   ManageOpenPositions();
   ExportMarketContext(false);
   ExportEaState(false);
   UpdateChartComment();
  }
//+------------------------------------------------------------------+
