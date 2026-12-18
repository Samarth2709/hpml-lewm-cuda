`timescale 1ns/1ps
`default_nettype none
// FPGA v2 Predictor Engine: single-token (R=1) candidate-batched vector engine.
//
// Architectural upgrades over v1 (experiments/fpga_2026_11_14/rtl/wm_engine.v):
//   1. Split datapath: L bare MAC lanes for MATVEC/SUM/SUMSQ/DOT + narrow EW_L-lane
//      time-multiplexed elementwise unit (shifter + saturating adder), cutting LUTs >60%.
//   2. R=1 token-batched execution with dynamic k_len in {1,2,3} for K/V-cached causal
//      attention and shared-prefix tree execution (zero idle rows).
//   3. Per-row 16-bit unsigned mantissa scaling (MANTISSA_SCALE=1) in the MATVEC output
//      scalar stage, enabling high-accuracy W=8 weights (93.6 Mbit -> on-chip URAM).
//   4. Optional DSP48E2 dual-MAC packing (DUAL_MAC=1, W=8, A_MV=9, even C): pairs candidates
//      2*p and 2*p+1 into a single 27x18 signed multiplier per lane (2 MACs / DSP48E2).

module wm_vmem_v2 #(parameter integer DW = 256, parameter integer AW = 11) (
    input  wire clk, input wire re, input wire [AW-1:0] ra, output reg [DW-1:0] rq,
    input  wire we, input wire [AW-1:0] wa, input wire [DW-1:0] wd);
    reg [DW-1:0] mem [0:(1<<AW)-1];
    always @(posedge clk) begin
        if (re) rq <= mem[ra];
        if (we) mem[wa] <= wd;
    end
endmodule

module wm_act_v2 #(parameter TABLE = "act_table.hex") (
    input  wire clk, input wire en, input wire [1:0] fn, input wire signed [15:0] v, output reg signed [15:0] y);
    reg [31:0] tbl [0:2047];
    initial $readmemh(TABLE, tbl);
    wire signed [11:0] idx = {{2{v[15]}}, v[15:6]} + (fn == 2'd3 ? 12'sd512 : 12'sd256);
    wire [8:0] ic = (idx < 0) ? 9'd0 : (idx >= 12'sd512) ? 9'd511 : idx[8:0];
    reg [31:0] row; reg [5:0] t1; reg [1:0] fn1; reg signed [15:0] v1; reg lo, hi;
    wire signed [15:0] val = row[31:16], diff = row[15:0];
    wire signed [22:0] interp = $signed({{7{val[15]}}, val}) + (($signed(diff) * $signed({1'b0, t1}) + 23'sd32) >>> 6);
    always @(posedge clk) if (en) begin
        row <= tbl[{fn, ic}]; t1 <= v[5:0]; fn1 <= fn; v1 <= v; lo <= idx < 0; hi <= idx >= 12'sd512;
        if (fn1 == 2'd0) y <= v1;
        else if (lo) y <= 16'sd0;
        else if (hi) y <= (fn1 == 2'd3) ? 16'sd16384 : v1;
        else y <= interp[15:0];
    end
endmodule

module wm_scalar_v2 #(
    parameter [17:0] MREC = 18'd87381, parameter [39:0] NUM = 40'd952205001410,
    parameter integer KSH = 25, parameter TABLE = "act_table.hex") (
    input  wire clk, input wire rst, input wire en, input wire start,
    input  wire [1:0] cmd, input wire [1:0] klen, input wire [17:0] eps,
    input  wire signed [47:0] accr, input wire [95:0] score,
    output reg  signed [15:0] mean, output reg [17:0] rm, output reg [5:0] shv,
    output wire [53:0] p, output reg done);

    reg [17:0] p_a [0:2]; reg [15:0] e_a [0:2];
    wire signed [31:0] score_a [0:2];
    assign score_a[0] = score[31:0];
    assign score_a[1] = score[63:32];
    assign score_a[2] = score[95:64];
    assign p = {p_a[2], p_a[1], p_a[0]};

    localparam IDLE=0, MEANA=1, MEANB=2, MEAN=3, INV0=4, INV1=5, INV2=6, SQRT=7, DIV0=8, DIV=9, INV3=10,
               SM0=11, SM1=12, SM2=13, SM3=14, SM4=15, SM5=16, SM6=17, SM7=18, FIN=19;
    reg [4:0] st, ret; reg [1:0] j, kl_r; reg [5:0] it;
    reg [47:0] s, sn; reg [4:0] e2; reg [23:0] root; reg [25:0] rem;
    reg [39:0] dnum, q; reg [24:0] drem; reg [23:0] dden;
    reg signed [31:0] mreg; reg [16:0] esum; reg [17:0] psum;
    reg signed [15:0] act_in; wire signed [15:0] act_out;
    wm_act_v2 #(.TABLE(TABLE)) u_exp (.clk(clk), .en(en), .fn(2'd3), .v(act_in), .y(act_out));

    reg signed [24:0] msel; reg signed [43:0] mprod_r;
    wire signed [43:0] mprod = mprod_r + 44'sd8388608;
    reg [4:0] e2c; integer k;
    always @* begin e2c = 5'd0; for (k = 0; k < 24; k = k + 1) if (s[2*k +: 2] != 2'b00) e2c = 5'd23 - k[4:0]; end
    wire [25:0] rem_in = {rem[23:0], sn[47:46]};
    wire [25:0] trial = {root, 2'b01};
    wire [24:0] drem_in = {drem[23:0], dnum[39]};
    wire signed [31:0] s0 = score_a[0], s1 = score_a[1], s2 = score_a[2];
    wire signed [31:0] m01 = (kl_r >= 2'd2 && s1 > s0) ? s1 : s0;
    wire signed [31:0] mx  = (kl_r >= 2'd3 && s2 > m01) ? s2 : m01;
    wire signed [31:0] sj  = (j == 2'd0) ? s0 : (j == 2'd1) ? s1 : s2;
    wire signed [32:0] dj  = sj - mreg;
    wire [15:0] ej = e_a[j];
    wire [6:0] shc = KSH - {2'b00, e2};

    always @(posedge clk) begin
        if (rst) begin
            st <= IDLE; done <= 1'b0; mean <= 0; rm <= 0; shv <= 0;
            p_a[0] <= 0; p_a[1] <= 0; p_a[2] <= 0;
        end else if (en) begin
            done <= 1'b0;
            case (st)
            IDLE: if (start) begin
                kl_r <= klen;
                st <= (cmd == 2'd0) ? MEANA : (cmd == 2'd1) ? INV0 : SM0;
            end
            MEANA: begin msel <= accr[24:0]; st <= MEANB; end
            MEANB: begin mprod_r <= msel * $signed({1'b0, MREC}); st <= MEAN; end
            MEAN:  begin mean <= mprod[39:24]; st <= FIN; end
            INV0:  begin s <= accr + {30'd0, eps}; st <= INV1; end
            INV1:  begin e2 <= e2c; st <= INV2; end
            INV2:  begin sn <= s << {e2, 1'b0}; root <= 0; rem <= 0; it <= 6'd24; st <= SQRT; end
            SQRT: begin
                if (rem_in >= trial) begin rem <= rem_in - trial; root <= {root[22:0], 1'b1}; end
                else begin rem <= rem_in; root <= {root[22:0], 1'b0}; end
                sn <= {sn[45:0], 2'b00}; it <= it - 6'd1;
                if (it == 6'd1) st <= DIV0;
            end
            DIV0: begin dnum <= NUM; dden <= root; q <= 0; drem <= 0; it <= 6'd40; ret <= INV3; st <= DIV; end
            DIV: begin
                if (drem_in >= {1'b0, dden}) begin drem <= drem_in - {1'b0, dden}; q <= {q[38:0], 1'b1}; end
                else begin drem <= drem_in; q <= {q[38:0], 1'b0}; end
                dnum <= {dnum[38:0], 1'b0}; it <= it - 6'd1;
                if (it == 6'd1) st <= ret;
            end
            INV3: begin rm <= q[17:0]; shv <= shc[6] ? 6'd0 : shc[5:0]; st <= FIN; end
            SM0:  begin
                mreg <= mx; j <= 0; esum <= 0; psum <= 0;
                p_a[0] <= 0; p_a[1] <= 0; p_a[2] <= 0;
                st <= SM1;
            end
            SM1: begin act_in <= (dj < -33'sd32768) ? -16'sd32768 : dj[15:0]; st <= SM2; end
            SM2: st <= SM3;
            SM3: st <= SM4;
            SM4: begin
                e_a[j] <= act_out; esum <= esum + {1'b0, act_out};
                if ({1'b0, j} + 3'd1 == {1'b0, kl_r}) begin j <= 0; st <= SM5; end
                else begin j <= j + 2'd1; st <= SM1; end
            end
            SM5: if ({1'b0, j} + 3'd1 == {1'b0, kl_r}) st <= SM7;
                 else begin dnum <= {9'd0, ej, 15'd0}; dden <= {7'd0, esum}; q <= 0; drem <= 0; it <= 6'd40; ret <= SM6; st <= DIV; end
            SM6: begin p_a[j] <= q[17:0]; psum <= psum + q[17:0]; j <= j + 2'd1; st <= SM5; end
            SM7: begin p_a[kl_r - 2'd1] <= 18'd32768 - psum; st <= FIN; end
            FIN: begin done <= 1'b1; st <= IDLE; end
            default: st <= IDLE;
            endcase
        end
    end
endmodule

// Narrow time-multiplexed EW_L-lane elementwise shifter + saturating adder
module wm_ew_unit #(parameter integer EW_L = 2) (
    input  wire [EW_L*16-1:0] a_in,
    input  wire [EW_L*18-1:0] b_in,
    input  wire [EW_L*16-1:0] c_in,
    input  wire signed [15:0] mean_r,
    input  wire               presub,
    input  wire               cen,
    input  wire [4:0]         ew_sh,
    output wire [EW_L*16-1:0] y_out);

    reg [16:0] ew_m; integer mk;
    always @* for (mk = 0; mk < 17; mk = mk + 1) ew_m[mk] = ew_sh <= mk[4:0];

    genvar ge;
    generate for (ge = 0; ge < EW_L; ge = ge + 1) begin : g_ew
        wire signed [15:0] a_l = a_in[ge*16 +: 16];
        wire signed [16:0] a_s = a_l - (presub ? mean_r : 16'sd0);
        wire signed [17:0] b_s = b_in[ge*18 +: 18];
        wire signed [34:0] prod = a_s * b_s;
        wire               p_sg = prod[34];
        wire [35:0] x0 = {prod, 1'b0};
        wire [33:0] x1 = ew_sh[4] ? {{14{p_sg}}, x0[35:16]} : x0[33:0];
        wire [25:0] x2 = ew_sh[3] ? x1[33:8] : x1[25:0];
        wire [21:0] x3 = ew_sh[2] ? x2[25:4] : x2[21:0];
        wire [19:0] x4 = ew_sh[1] ? x3[21:2] : x3[19:0];
        wire [18:0] x5 = ew_sh[0] ? x4[19:1] : x4[18:0];
        wire        big = |((prod[33:17] ^ {17{p_sg}}) & ew_m);
        wire signed [15:0] c_l = c_in[ge*16 +: 16];
        wire signed [19:0] ysum = $signed(x5[18:1]) + (cen ? c_l : 16'sd0) + $signed({19'd0, x5[0]});
        wire        y_hi = big ? !p_sg : (!ysum[19] && ysum[18:15] != 4'b0000);
        wire        y_lo = big ?  p_sg : ( ysum[19] && ysum[18:15] != 4'b1111);
        assign y_out[ge*16 +: 16] = y_hi ? 16'sd32767 : y_lo ? -16'sd32768 : ysum[15:0];
    end endgenerate
endmodule

module wm_engine_v2 #(
    parameter integer L = 16,
    parameter integer EW_L = 2,
    parameter integer W = 8,
    parameter integer MAW = 11,
    parameter integer PCW = 10,
    parameter integer C = 1,
    parameter integer MANTISSA_SCALE = 1,
    parameter integer DUAL_MAC = 0,
    parameter integer A_MV = 16,
    parameter PROG = "prog.hex",
    parameter TABLE = "act_table.hex",
    parameter [17:0] MREC = 18'd87381,
    parameter [39:0] NUM = 40'd952205001410,
    parameter integer KSH = 25,
    parameter integer DR_EW = 4,
    parameter integer DR_RED = 9,
    parameter integer DR_MV = 14) (
    input  wire clk, input wire rst, input wire start, output reg done, output wire busy,
    input  wire [L*W-1:0] w_data, input wire w_valid, output wire w_ready,
    input  wire [L*16-1:0] d_data, input wire d_valid, output wire d_ready,
    output wire [L*16-1:0] o_data, output wire o_valid, input wire o_ready,
    output reg [47:0] cyc_active, output reg [47:0] mac_count, output reg [PCW-1:0] pc,
    output wire op_done, output wire en);

    localparam A = 16, AW = 13;
    localparam CW = (C > 1) ? $clog2(C) : 1;
    localparam EW_STEPS = L / EW_L;
    localparam EWSW = (EW_STEPS > 1) ? $clog2(EW_STEPS) : 1;
    localparam OP_HALT=0, OP_LOAD=1, OP_STORE=2, OP_EW=3, OP_MATVEC=4, OP_SUM=5, OP_SUMSQ=6, OP_DOT=7,
               OP_LNMEAN=8, OP_LNINV=9, OP_SOFTMAX=10;
    localparam S_IDLE=0, S_FETCH=1, S_DEC=2, S_RUN=3, S_DRAIN=4, S_SCAL=5, S_DONE=6;

    // ---------------- program ROM ----------------
    reg [127:0] rom [0:(1<<PCW)-1];
    initial $readmemh(PROG, rom);
    reg [127:0] ir;
    wire [3:0]    i_op     = ir[3:0];
    wire [AW-1:0] i_dst    = ir[16:4],  i_a = ir[29:17], i_b = ir[42:30], i_c = ir[55:43];
    wire [9:0]    i_nw     = ir[65:56];
    wire [11:0]   i_nout   = ir[77:66];
    wire [5:0]    i_sh     = ir[83:78];
    wire [17:0]   i_imm    = ir[101:84];
    wire          i_presub = ir[102];
    wire [1:0]    i_bsel   = ir[104:103];
    wire [1:0]    i_bidx   = ir[106:105];
    wire          i_cen    = ir[110];
    wire          i_dynsh  = ir[111];
    wire [1:0]    i_act    = ir[113:112];
    wire [1:0]    i_jrow   = ir[115:114];
    wire [1:0]    i_klen   = ir[117:116];

    wire is_mv  = i_op == OP_MATVEC;
    wire is_ew  = i_op == OP_EW;
    wire is_dot = i_op == OP_DOT;
    wire is_sum = i_op == OP_SUM || i_op == OP_SUMSQ;

    // ---------------- control ----------------
    reg [2:0] st;
    reg [9:0] ci;
    reg [11:0] cn;
    reg [1:0] ph;
    reg [EWSW-1:0] ew_sub;
    reg [4:0] drain;
    reg hdr_next;
    reg [CW-1:0] cand, t1cand;
    wire cand_last = (cand == C - 1);
    wire run = (st == S_RUN);

    // Phase sequencing:
    //   MATVEC: 1 phase per word (ph=0)
    //   SUM/SUMSQ: 1 phase per word (or 2 phases when DUAL_MAC=1 to time-share the single 27x18 DSP)
    //   DOT: 2 phases per word (or 3 phases when DUAL_MAC=1: ph=0 read A, ph=1 read B + mul c0, ph=2 mul c1)
    //   EW: read A (ph=0), optionally read B (ph=1 if bsel==0), optionally read C (ph=1/2 if cen),
    //       then execute EW_STEPS sub-steps (ew_exec=1, ew_sub=0..EW_STEPS-1)
    reg ew_exec;
    wire dm_active = (DUAL_MAC != 0) && (W == 8) && ((C % 2) == 0);
    wire ew_rd_last = (ph == 2'd0) ? !(i_bsel == 2'd0 || i_cen)
                    : (ph == 2'd1) ? !(i_bsel == 2'd0 && i_cen) : 1'b1;
    wire ph_last = is_ew ? (ew_exec && (ew_sub == EW_STEPS - 1))
                 : is_dot ? (dm_active ? (ph == 2'd2) : (ph == 2'd1))
                 : is_sum ? (dm_active ? (ph == 2'd1) : (ph == 2'd0))
                 : 1'b1;
    wire ph_isB  = !ew_exec && (ph == 2'd1) && (is_dot || (is_ew && i_bsel == 2'd0));
    wire ph_isC  = !ew_exec && is_ew && i_cen && ((ph == 2'd2) || (ph == 2'd1 && i_bsel != 2'd0));

    wire iss_hdr   = run && is_mv && hdr_next;
    wire iss_word  = run && (is_mv ? !hdr_next
                           : is_dot ? (ph <= 2'd1)
                           : is_sum ? (ph == 2'd0)
                           : (is_ew && !ew_exec));
    wire iss_fire  = run && ((is_mv && !hdr_next) || ((is_sum || is_dot) && ph_last));
    wire dm_sel1   = dm_active && run && (is_sum ? (ph == 2'd1) : is_dot ? (ph == 2'd2) : 1'b0);
    wire iss_ew_go = run && is_ew && ew_exec;
    wire iss_needw = run && is_mv;
    wire iss_needd = run && (i_op == OP_LOAD);
    wire iss_store = run && (i_op == OP_STORE);
    wire word_last = (ci == i_nw - 10'd1);
    wire [AW-1:0] iss_addr = (ph_isB ? i_b : ph_isC ? i_c : i_a) + {3'd0, ci};

    assign en      = !((iss_needw && !w_valid) || (iss_needd && !d_valid) || (o_valid && !o_ready));
    assign w_ready = iss_needw && !(o_valid && !o_ready);
    assign d_ready = iss_needd && !(o_valid && !o_ready);
    assign busy    = (st != S_IDLE) && (st != S_DONE);

    reg sc_start;
    wire [C-1:0] sc_done_c;
    wire sc_done = sc_done_c[0];
    assign op_done = en && ((st == S_DRAIN && drain == 5'd0) || (st == S_SCAL && sc_done));

    // Tag pipeline for MAC/MATVEC/DOT/SUM/SUMSQ (stages 1..11)
    reg [11:1] tv, thdr, tfirst, tlast;
    reg [9:0]  ew_ci_r;
    reg        ew_go1, ew_last1;
    reg [EWSW-1:0] ew_sub1;
    reg        t1A, t1B, t1C, t1store;
    reg [L*W-1:0] wq0, wq1;
    // Header word: {mr[61:46] (16b), sh[45:40] (6b), bias[39:0] (40b)}
    reg [61:0] h3, h4, h5, h6;
    reg [5:0]  hsh_cur, res_sh;
    reg [15:0] hmr_cur, res_mr;
    reg        pk_we;
    reg [7:0]  pk_cnt;
    reg [9:0]  pk_widx;

    always @(posedge clk) begin
        if (rst) begin
            st <= S_IDLE; done <= 1'b0; pc <= 0; cyc_active <= 0; mac_count <= 0; sc_start <= 1'b0;
            tv <= 0; thdr <= 0; tfirst <= 0; tlast <= 0; t1A <= 0; t1B <= 0; t1C <= 0; t1store <= 0;
            ew_exec <= 0; ew_sub <= 0; ew_go1 <= 0; ew_last1 <= 0; ew_sub1 <= 0; ew_ci_r <= 0;
            pk_we <= 0; pk_cnt <= 0; pk_widx <= 0; hsh_cur <= 0; res_sh <= 0; hmr_cur <= 16'd1; res_mr <= 16'd1;
        end else if (en) begin
            if (busy) cyc_active <= cyc_active + 48'd1;
            sc_start <= 1'b0;

            t1A <= iss_word && !ph_isB && !ph_isC;
            t1B <= iss_word && ph_isB;
            t1C <= iss_word && ph_isC;
            t1store <= iss_store;
            t1cand <= cand;

            ew_go1 <= iss_ew_go;
            ew_last1 <= iss_ew_go && (ew_sub == EW_STEPS - 1);
            ew_sub1 <= ew_sub;
            ew_ci_r <= ci;

            tv[1]     <= iss_fire;
            thdr[1]   <= iss_hdr;
            tfirst[1] <= iss_fire && (ci == 10'd0) && !is_mv;
            tlast[1]  <= iss_fire && word_last;
            tv[11:2]     <= tv[10:1];
            thdr[11:2]   <= thdr[10:1];
            tfirst[11:2] <= tfirst[10:1];
            tlast[11:2]  <= tlast[10:1];

            wq0 <= w_data; wq1 <= wq0;
            if (thdr[2]) h3 <= wq1[61:0];
            h4 <= h3; h5 <= h4; h6 <= h5;

            if (iss_fire) mac_count <= mac_count + L * C;
            if (iss_ew_go) mac_count <= mac_count + EW_L * C;

            if (thdr[6]) begin
                hsh_cur <= h6[45:40];
                hmr_cur <= MANTISSA_SCALE ? h6[61:46] : 16'd1;
            end
            if (tv[6] && tlast[6]) begin
                res_sh <= is_mv ? hsh_cur : i_sh;
                res_mr <= is_mv ? hmr_cur : 16'd1;
            end
            pk_we <= 1'b0;
            if (st == S_DEC) begin
                pk_cnt <= 0; pk_widx <= 0;
            end else begin
                if (pk_we) pk_widx <= pk_widx + 10'd1;
                if (tlast[11] && is_mv) begin
                    if (pk_cnt == L - 1) begin pk_cnt <= 0; pk_we <= 1'b1; end
                    else pk_cnt <= pk_cnt + 8'd1;
                end
            end

            case (st)
            S_IDLE: if (start) begin pc <= 0; done <= 1'b0; cyc_active <= 0; mac_count <= 0; st <= S_FETCH; end
            S_FETCH: begin ir <= rom[pc]; st <= S_DEC; end
            S_DEC: begin
                ci <= 0; cn <= 0; ph <= 0; cand <= 0; hdr_next <= 1'b1; ew_exec <= 1'b0; ew_sub <= 0;
                if (i_op == OP_HALT) begin done <= 1'b1; st <= S_DONE; end
                else if (i_op == OP_LNMEAN || i_op == OP_LNINV || i_op == OP_SOFTMAX) begin sc_start <= 1'b1; st <= S_SCAL; end
                else st <= S_RUN;
            end
            S_RUN: begin
                if (i_op == OP_LOAD || i_op == OP_STORE) begin
                    if (word_last) begin
                        ci <= 0;
                        if (cand_last) begin drain <= (i_op == OP_STORE) ? 5'd2 : 5'd1; st <= S_DRAIN; end
                        else cand <= cand + 1'd1;
                    end else ci <= ci + 10'd1;
                end else if (is_mv) begin
                    if (hdr_next) hdr_next <= 1'b0;
                    else if (word_last) begin
                        ci <= 0; hdr_next <= 1'b1;
                        if (cn == i_nout - 12'd1) begin drain <= DR_MV[4:0]; st <= S_DRAIN; end
                        else cn <= cn + 12'd1;
                    end else ci <= ci + 10'd1;
                end else if (is_ew) begin
                    if (!ew_exec) begin
                        if (ew_rd_last) begin ew_exec <= 1'b1; ew_sub <= 0; ph <= 0; end
                        else ph <= ph + 2'd1;
                    end else begin
                        if (ew_sub == EW_STEPS - 1) begin
                            ew_exec <= 1'b0; ew_sub <= 0;
                            if (word_last) begin drain <= DR_EW[4:0]; st <= S_DRAIN; end
                            else ci <= ci + 10'd1;
                        end else ew_sub <= ew_sub + 1'd1;
                    end
                end else begin
                    if (ph_last) begin
                        ph <= 0;
                        if (word_last) begin drain <= DR_RED[4:0]; st <= S_DRAIN; end
                        else ci <= ci + 10'd1;
                    end else ph <= ph + 2'd1;
                end
            end
            S_DRAIN: if (drain == 5'd0) begin pc <= pc + 10'd1; st <= S_FETCH; end else drain <= drain - 5'd1;
            S_SCAL:  if (sc_done) begin pc <= pc + 10'd1; st <= S_FETCH; end
            S_DONE:  if (start) begin pc <= 0; done <= 1'b0; cyc_active <= 0; mac_count <= 0; st <= S_FETCH; end
            default: st <= S_IDLE;
            endcase
        end
    end

    // ---------------- per-candidate datapaths ----------------
    wire [L*A-1:0] rq_c [0:C-1];
    assign o_valid = t1store;
    assign o_data  = rq_c[t1cand];

    // Wire arrays to support optional DUAL_MAC pairing across candidates 2*p and 2*p+1
    wire signed [L*17-1:0] opa_c [0:C-1];
    wire signed [L*18-1:0] opb_c [0:C-1];
    wire signed [L*35-1:0] prod_c [0:C-1];

    reg dm_sel1_d1, dm_sel1_d2;
    always @(posedge clk) if (rst) begin dm_sel1_d1 <= 0; dm_sel1_d2 <= 0; end
                          else if (en) begin dm_sel1_d1 <= dm_sel1; dm_sel1_d2 <= dm_sel1_d1; end

    genvar gc, gl, gg, gp;
    generate
      if ((DUAL_MAC != 0) && (W == 8) && ((C % 2) == 0)) begin : g_dualmac
        // STRICTLY ONE 27x18 signed DSP48E2 multiplier per lane pair (0.5 DSP48E2 per candidate lane):
        //   - On MATVEC: packs 2 candidates' 9-bit signed activations into 27-bit A * 8-bit W -> BOTH products in 1 cycle.
        //   - On SUM/SUMSQ/DOT (<0.5% of ops): time-shares the SAME multiplier across candidate 0 (dm_sel1_d2=0) and 1 (dm_sel1_d2=1).
        for (gp = 0; gp < C / 2; gp = gp + 1) begin : g_pair
          for (gl = 0; gl < L; gl = gl + 1) begin : g_dlane
            wire signed [16:0] a0_raw = opa_c[2*gp][gl*17 +: 17];
            wire signed [16:0] a1_raw = opa_c[2*gp+1][gl*17 +: 17];
            wire signed [17:0] b0_raw = opb_c[2*gp][gl*18 +: 18];
            wire signed [17:0] b1_raw = opb_c[2*gp+1][gl*18 +: 18];
            wire signed [16:0] a0_rnd = (a0_raw + 17'sd64) >>> 7;
            wire signed [16:0] a1_rnd = (a1_raw + 17'sd64) >>> 7;
            wire signed [8:0]  a0_q = (a0_rnd > 17'sd255) ? 9'sd255 : (a0_rnd < -17'sd256) ? -9'sd256 : a0_rnd[8:0];
            wire signed [8:0]  a1_q = (a1_rnd > 17'sd255) ? 9'sd255 : (a1_rnd < -17'sd256) ? -9'sd256 : a1_rnd[8:0];
            wire signed [7:0]  w_q  = b0_raw[7:0];
            wire signed [26:0] a_pack = {a0_q, 18'd0} + {{18{a1_q[8]}}, a1_q};

            wire signed [26:0] dsp_a = is_mv ? a_pack : (dm_sel1_d2 ? {{10{a1_raw[16]}}, a1_raw} : {{10{a0_raw[16]}}, a0_raw});
            wire signed [17:0] dsp_b = is_mv ? {{10{w_q[7]}}, w_q} : (dm_sel1_d2 ? b1_raw : b0_raw);

            reg signed [26:0] dsp_a_r;
            reg signed [17:0] dsp_b_r;
            reg signed [44:0] p_dsp, p0_hold;
            reg               mv_d1, mv_d2;
            always @(posedge clk) if (en) begin
                dsp_a_r <= dsp_a;
                dsp_b_r <= dsp_b;
                p_dsp   <= dsp_a_r * dsp_b_r;
                p0_hold <= p_dsp;
                mv_d1   <= is_mv;
                mv_d2   <= mv_d1;
            end
            wire signed [17:0] lo_prod = p_dsp[17:0];
            wire signed [17:0] hi_prod = $signed({p_dsp[34], p_dsp[34:18]}) + $signed({17'd0, p_dsp[17]});
            assign prod_c[2*gp][gl*35 +: 35]   = mv_d2 ? {{17{hi_prod[17]}}, hi_prod} : p0_hold[34:0];
            assign prod_c[2*gp+1][gl*35 +: 35] = mv_d2 ? {{17{lo_prod[17]}}, lo_prod} : p_dsp[34:0];
          end
        end
      end else begin : g_stdmac
        for (gc = 0; gc < C; gc = gc + 1) begin : g_cm
          for (gl = 0; gl < L; gl = gl + 1) begin : g_mlane
            reg signed [16:0] opa_r;
            reg signed [17:0] opb_r;
            reg signed [34:0] prod_r;
            always @(posedge clk) if (en) begin
                opa_r  <= opa_c[gc][gl*17 +: 17];
                opb_r  <= opb_c[gc][gl*18 +: 18];
                prod_r <= opa_r * opb_r;
            end
            assign prod_c[gc][gl*35 +: 35] = prod_r;
          end
        end
      end
    endgenerate

    generate for (gc = 0; gc < C; gc = gc + 1) begin : g_c
        wire signed [15:0] sc_mean;
        wire [17:0] sc_rm;
        wire [5:0]  sc_sh;
        wire [53:0] sc_p;
        reg  signed [47:0] accr;
        reg  signed [31:0] score_a [0:2];
        wire [95:0] score = {score_a[2], score_a[1], score_a[0]};
        wire [1:0]  sc_cmd = (i_op == OP_LNMEAN) ? 2'd0 : (i_op == OP_LNINV) ? 2'd1 : 2'd2;
        wm_scalar_v2 #(.MREC(MREC), .NUM(NUM), .KSH(KSH), .TABLE(TABLE)) u_sc (
            .clk(clk), .rst(rst), .en(en), .start(sc_start), .cmd(sc_cmd), .klen(i_klen),
            .eps(i_imm), .accr(accr), .score(score),
            .mean(sc_mean), .rm(sc_rm), .shv(sc_sh), .p(sc_p), .done(sc_done_c[gc]));

        reg [L*A-1:0] ra, rb, rc, ew_wd, pk_word, pk_wd;
        reg signed [41:0] psum [0:L/4-1];
        reg signed [43:0] total;
        reg signed [47:0] acc, res;
        reg signed [63:0] scaled_r;
        reg signed [15:0] y8;
        wire signed [15:0] y10;
        reg ew_we_c;
        reg [AW-1:0] ew_wa_c;

        wire [17:0] bscal = (i_bidx == 2'd0) ? sc_rm : (i_bidx == 2'd1) ? sc_p[17:0]
                          : (i_bidx == 2'd2) ? sc_p[35:18] : sc_p[53:36];

        // Bare MAC lane operand feed (NO barrel shifter, NO saturation, NO EW muxes!)
        for (gl = 0; gl < L; gl = gl + 1) begin : g_mac_in
            wire signed [15:0] a_l = ra[gl*A +: A];
            wire signed [16:0] a_s = a_l - (i_presub ? sc_mean : 16'sd0);
            wire signed [15:0] b_l = rb[gl*A +: A];
            wire signed [W-1:0] w_l = wq1[gl*W +: W];
            // Bare MAC only needs: w_l (MATVEC), b_l (DOT), 1 (SUM), a_s (SUMSQ)
            wire signed [17:0] b_s = is_mv ? w_l : is_dot ? b_l : (i_op == OP_SUM) ? 18'sd1 : a_s;
            assign opa_c[gc][gl*17 +: 17] = a_s;
            assign opb_c[gc][gl*18 +: 18] = b_s;
        end

        // Adder tree over L bare MAC products
        for (gg = 0; gg < L/4; gg = gg + 1) begin : g_ps
            wire signed [34:0] p0 = prod_c[gc][(4*gg+0)*35 +: 35];
            wire signed [34:0] p1 = prod_c[gc][(4*gg+1)*35 +: 35];
            wire signed [34:0] p2 = prod_c[gc][(4*gg+2)*35 +: 35];
            wire signed [34:0] p3 = prod_c[gc][(4*gg+3)*35 +: 35];
            always @(posedge clk) if (en) psum[gg] <= p0 + p1 + p2 + p3;
        end
        reg signed [43:0] tot_c; integer ti;
        always @* begin tot_c = 44'sd0; for (ti = 0; ti < L/4; ti = ti + 1) tot_c = tot_c + psum[ti]; end

        // Narrow EW_L-lane time-multiplexed Elementwise unit
        wire [4:0] ew_sh = i_dynsh ? sc_sh[4:0] : i_sh[4:0];
        reg [EW_L*16-1:0] ew_a_slice, ew_c_slice;
        reg [EW_L*18-1:0] ew_b_slice;
        wire [EW_L*16-1:0] ew_y_slice;
        integer ei;
        always @* begin
            for (ei = 0; ei < EW_L; ei = ei + 1) begin
                ew_a_slice[ei*16 +: 16] = ra[(ew_sub1 * EW_L + ei) * 16 +: 16];
                ew_c_slice[ei*16 +: 16] = rc[(ew_sub1 * EW_L + ei) * 16 +: 16];
                ew_b_slice[ei*18 +: 18] = (i_bsel == 2'd0) ? {{2{rb[(ew_sub1 * EW_L + ei) * 16 + 15]}}, rb[(ew_sub1 * EW_L + ei) * 16 +: 16]}
                                        : (i_bsel == 2'd1) ? $signed(bscal)
                                        : $signed(i_imm);
            end
        end
        wm_ew_unit #(.EW_L(EW_L)) u_ew (
            .a_in(ew_a_slice), .b_in(ew_b_slice), .c_in(ew_c_slice),
            .mean_r(sc_mean), .presub(i_presub), .cen(i_cen), .ew_sh(ew_sh), .y_out(ew_y_slice));

        // Scalar accumulator + optional 16-bit mantissa scale + round + saturate + activation LUT
        wire signed [47:0] acc_next = thdr[6] ? $signed({{8{h6[39]}}, h6[39:0]}) : ((tfirst[6] ? 48'sd0 : acc) + total);
        wire signed [63:0] res_ext  = res;
        wire signed [63:0] mr_ext   = $signed({48'd0, res_mr});
        wire signed [63:0] sc_val   = MANTISSA_SCALE ? (res_ext * mr_ext) : res_ext;
        wire signed [64:0] rs1      = $signed({scaled_r, 1'b0}) >>> res_sh;
        wire signed [64:0] yfull    = (rs1 >>> 1) + $signed({64'd0, rs1[0]});
        wire [L*A-1:0]     pk_next  = {y10, pk_word[L*A-1:A]};

        always @(posedge clk) begin
            if (rst) begin
                accr <= 0; score_a[0] <= 0; score_a[1] <= 0; score_a[2] <= 0; ew_we_c <= 0;
            end else if (en) begin
                if (t1A) ra <= rq_c[gc];
                if (t1B) rb <= rq_c[gc];
                if (t1C) rc <= rq_c[gc];
                if (ew_go1) ew_wd[ew_sub1 * EW_L * 16 +: EW_L * 16] <= ew_y_slice;
                ew_we_c <= ew_last1;
                ew_wa_c <= i_dst + {3'd0, ew_ci_r};

                total <= tot_c;
                if (thdr[6] || tv[6]) acc <= acc_next;
                if (tv[6] && tlast[6]) res <= acc_next;
                scaled_r <= sc_val;
                y8 <= (yfull > 65'sd32767) ? 16'sd32767 : (yfull < -65'sd32768) ? -16'sd32768 : yfull[15:0];
                if (tlast[7] && is_sum) accr <= res;
                if (tlast[8] && is_dot) score_a[i_jrow] <= yfull[31:0];
                if (tlast[11] && is_mv) begin pk_word <= pk_next; pk_wd <= pk_next; end
            end
        end

        wm_act_v2 #(.TABLE(TABLE)) u_act (.clk(clk), .en(en), .fn(i_act), .v(y8), .y(y10));

        wire load_we = iss_needd && en && (cand == gc);
        wire m_we = load_we || (en && (ew_we_c || pk_we));
        wire [AW-1:0] m_wa = load_we ? (i_dst + {3'd0, ci}) : ew_we_c ? ew_wa_c : (i_dst + {3'd0, pk_widx});
        wire [L*A-1:0] m_wd = load_we ? d_data : ew_we_c ? ew_wd : pk_wd;
        wm_vmem_v2 #(.DW(L*A), .AW(MAW)) u_mem (
            .clk(clk), .re(en), .ra(iss_addr[MAW-1:0]), .rq(rq_c[gc]),
            .we(m_we), .wa(m_wa[MAW-1:0]), .wd(m_wd));
    end endgenerate
endmodule
`default_nettype wire
