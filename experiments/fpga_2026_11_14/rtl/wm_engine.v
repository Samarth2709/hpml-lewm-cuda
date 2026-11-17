// World-model predictor engine: a small programmed vector machine.
// C candidates x R token rows share every weight word; L lanes per word; all shapes fixed by the program ROM.
// Multipliers = C * R * L. Each candidate has its own row memories and LayerNorm/softmax unit; control is shared.
// Value and cycle behaviour is specified by fixed.py / emit.py and checked bit-for-bit in simulation.
`default_nettype none

module wm_vmem #(parameter DW = 256, parameter AW = 10) (
    input  wire clk, input wire re, input wire [AW-1:0] ra, output reg [DW-1:0] rq,
    input  wire we, input wire [AW-1:0] wa, input wire [DW-1:0] wd);
    reg [DW-1:0] mem [0:(1<<AW)-1];
    integer i;
    initial for (i = 0; i < (1<<AW); i = i + 1) mem[i] = {DW{1'b0}};
    always @(posedge clk) begin
        if (we) mem[wa] <= wd;
        if (re) rq <= mem[ra];
    end
endmodule

// Table activation, 2 cycles. fn: 0 pass, 1 GELU, 2 SiLU, 3 exp. Entry = {value[15:0], step[15:0]}.
module wm_act #(parameter TABLE = "act_table.hex") (
    input wire clk, input wire en, input wire [1:0] fn, input wire signed [15:0] v, output reg signed [15:0] y);
    reg [31:0] tab [0:2047];
    initial $readmemh(TABLE, tab);
    wire signed [11:0] idx = (v >>> 6) + (fn == 2'd3 ? 12'sd512 : 12'sd256);
    reg [31:0] q; reg lo, hi; reg [5:0] t; reg signed [15:0] v1; reg [1:0] fn1;
    wire signed [15:0] val = q[31:16];
    wire signed [15:0] dif = q[15:0];
    wire signed [22:0] interp = dif * $signed({1'b0, t}) + 23'sd32;
    wire signed [15:0] mid = val + (interp >>> 6);
    always @(posedge clk) if (en) begin
        q <= tab[{fn, idx[8:0]}];
        lo <= idx < 0; hi <= idx >= 12'sd512; t <= v[5:0]; v1 <= v; fn1 <= fn;
        y <= (fn1 == 2'd0) ? v1 : lo ? 16'sd0 : hi ? (fn1 == 2'd3 ? 16'sd16384 : v1) : mid;
    end
endmodule

// LayerNorm statistics and causal softmax. Fixed cycle count per command.
module wm_scalar #(parameter R = 3, parameter [17:0] MREC = 0, parameter [39:0] NUM = 0,
                   parameter integer KSH = 25, parameter TABLE = "act_table.hex") (
    input wire clk, input wire rst, input wire en, input wire start, input wire [1:0] cmd,
    input wire [R*48-1:0] accr, input wire [R*R*32-1:0] score, input wire [17:0] eps,
    output wire [R*16-1:0] mean, output wire [R*18-1:0] rm, output wire [R*6-1:0] shv,
    output wire [R*R*18-1:0] p, output reg done);
    // registers are small arrays indexed by row; never computed bit offsets into a wide vector
    reg [15:0] mean_a [0:R-1]; reg [17:0] rm_a [0:R-1]; reg [5:0] sh_a [0:R-1]; reg [17:0] p_a [0:15]; reg [15:0] e_a [0:R-1];
    wire [47:0] accr_a [0:R-1]; wire signed [31:0] score_a [0:15];
    genvar ga, gb; integer ri;
    generate for (ga = 0; ga < R; ga = ga + 1) begin : g_flat
        assign mean[ga*16 +: 16] = mean_a[ga]; assign rm[ga*18 +: 18] = rm_a[ga]; assign shv[ga*6 +: 6] = sh_a[ga];
        assign accr_a[ga] = accr[ga*48 +: 48];
        for (gb = 0; gb < R; gb = gb + 1) begin : g_j
            assign p[(ga*R+gb)*18 +: 18] = p_a[ga*4+gb]; assign score_a[ga*4+gb] = score[(ga*R+gb)*32 +: 32];
        end
    end endgenerate
    localparam MEANA=18, MEANB=19;
    localparam IDLE=0, MEAN=1, INV0=2, INV1=3, INV2=4, SQRT=5, DIV0=6, DIV=7, INV3=8,
               SM0=9, SM1=10, SM2=11, SM3=12, SM4=13, SM5=14, SM6=15, SM7=16, FIN=17;
    reg [4:0] st, ret; reg [1:0] r, j; reg [5:0] it;
    reg [47:0] s, sn; reg [4:0] e2; reg [23:0] root; reg [25:0] rem;
    reg [39:0] dnum, q; reg [24:0] drem; reg [23:0] dden;
    reg signed [31:0] mreg; reg [16:0] esum; reg [17:0] psum;
    reg signed [15:0] act_in; wire signed [15:0] act_out;
    wm_act #(.TABLE(TABLE)) u_exp (.clk(clk), .en(en), .fn(2'd3), .v(act_in), .y(act_out));

    wire signed [47:0] acc_r = accr_a[r];
    reg signed [24:0] msel; reg signed [43:0] mprod_r;
    wire signed [43:0] mprod = mprod_r + 44'sd8388608;
    reg [4:0] e2c; integer k;
    always @* begin e2c = 5'd0; for (k = 0; k < 24; k = k + 1) if (s[2*k +: 2] != 2'b00) e2c = 5'd23 - k[4:0]; end
    wire [25:0] rem_in = {rem[23:0], sn[47:46]};
    wire [25:0] trial = {root, 2'b01};
    wire [24:0] drem_in = {drem[23:0], dnum[39]};
    wire signed [31:0] s0 = score_a[{r, 2'd0}], s1 = score_a[{r, 2'd1}], s2 = score_a[{r, 2'd2}];
    wire signed [31:0] m01 = (r >= 2'd1 && s1 > s0) ? s1 : s0;
    wire signed [31:0] mx = (r >= 2'd2 && s2 > m01) ? s2 : m01;
    wire signed [31:0] sj = (j == 2'd0) ? s0 : (j == 2'd1) ? s1 : s2;
    wire signed [32:0] dj = sj - mreg;
    wire [15:0] ej = e_a[j];
    wire [6:0] shc = KSH - {2'b00, e2};

    always @(posedge clk) begin
        if (rst) begin
            st <= IDLE; done <= 1'b0;
            for (ri = 0; ri < R; ri = ri + 1) begin mean_a[ri] <= 0; rm_a[ri] <= 0; sh_a[ri] <= 0; end
            for (ri = 0; ri < 16; ri = ri + 1) p_a[ri] <= 0;
        end
        else if (en) begin
            done <= 1'b0;
            case (st)
            IDLE: if (start) begin r <= 0; st <= (cmd == 2'd0) ? MEANA : (cmd == 2'd1) ? INV0 : SM0; end
            MEANA: begin msel <= acc_r[24:0]; st <= MEANB; end
            MEANB: begin mprod_r <= msel * $signed({1'b0, MREC}); st <= MEAN; end
            MEAN: begin
                mean_a[r] <= mprod[39:24];
                r <= r + 2'd1; st <= (r == R-1) ? FIN : MEANA;
            end
            INV0: begin s <= acc_r + {30'd0, eps}; st <= INV1; end
            INV1: begin e2 <= e2c; st <= INV2; end
            INV2: begin sn <= s << {e2, 1'b0}; root <= 0; rem <= 0; it <= 6'd24; st <= SQRT; end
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
            INV3: begin
                rm_a[r] <= q[17:0];
                sh_a[r] <= shc[6] ? 6'd0 : shc[5:0];
                r <= r + 2'd1; st <= (r == R-1) ? FIN : INV0;
            end
            SM0: begin mreg <= mx; j <= 0; esum <= 0; psum <= 0; st <= SM1; end
            SM1: begin act_in <= (dj < -33'sd32768) ? -16'sd32768 : dj[15:0]; st <= SM2; end
            SM2: st <= SM3;
            SM3: st <= SM4;
            SM4: begin
                e_a[j] <= act_out; esum <= esum + {1'b0, act_out};
                if (j == r) begin j <= 0; st <= SM5; end else begin j <= j + 2'd1; st <= SM1; end
            end
            SM5: if (j == r) st <= SM7;
                 else begin dnum <= {9'd0, ej, 15'd0}; dden <= {7'd0, esum}; q <= 0; drem <= 0; it <= 6'd40; ret <= SM6; st <= DIV; end
            SM6: begin p_a[{r, j}] <= q[17:0]; psum <= psum + q[17:0]; j <= j + 2'd1; st <= SM5; end
            SM7: begin
                p_a[{r, r}] <= 18'd32768 - psum;
                r <= r + 2'd1; st <= (r == R-1) ? FIN : SM0;
            end
            FIN: begin done <= 1'b1; st <= IDLE; end
            default: st <= IDLE;
            endcase
        end
    end
endmodule

module wm_engine #(
    parameter integer L = 16, parameter integer W = 8, parameter integer MAW = 10, parameter integer PCW = 10,
    parameter integer C = 1,
    parameter PROG = "prog.hex", parameter TABLE = "act_table.hex",
    parameter [17:0] MREC = 18'd87381, parameter [39:0] NUM = 40'd952205001410, parameter integer KSH = 25,
    parameter integer DR_EW = 6, parameter integer DR_RED = 9, parameter integer DR_MV = 13) (
    input  wire clk, input wire rst, input wire start, output reg done, output wire busy,
    input  wire [L*W-1:0] w_data, input wire w_valid, output wire w_ready,
    input  wire [L*16-1:0] d_data, input wire d_valid, output wire d_ready,
    output wire [L*16-1:0] o_data, output wire o_valid, input wire o_ready,
    output reg [47:0] cyc_active, output reg [47:0] mac_count, output reg [PCW-1:0] pc, output wire op_done, output wire en);
    localparam R = 3, A = 16, AW = 13;
    localparam CW = (C > 1) ? $clog2(C) : 1;
    localparam OP_HALT=0, OP_LOAD=1, OP_STORE=2, OP_EW=3, OP_MATVEC=4, OP_SUM=5, OP_SUMSQ=6, OP_DOT=7,
               OP_LNMEAN=8, OP_LNINV=9, OP_SOFTMAX=10;
    localparam S_IDLE=0, S_FETCH=1, S_DEC=2, S_RUN=3, S_DRAIN=4, S_SCAL=5, S_DONE=6;

    // ---------------- program ----------------
    reg [127:0] rom [0:(1<<PCW)-1];
    initial $readmemh(PROG, rom);
    reg [127:0] ir;
    wire [3:0]    i_op   = ir[3:0];
    wire [AW-1:0] i_dst  = ir[16:4],  i_a = ir[29:17], i_b = ir[42:30], i_c = ir[55:43];
    wire [9:0]    i_nw   = ir[65:56];
    wire [11:0]   i_nout = ir[77:66];
    wire [5:0]    i_sh   = ir[83:78];
    wire [17:0]   i_imm  = ir[101:84];
    wire          i_presub = ir[102];
    wire [1:0]    i_bsel = ir[104:103];   // 0 memory, 1 scalar, 2 immediate, 3 self
    wire [1:0]    i_bidx = ir[106:105];   // 0 RM, 1..3 P0..P2
    wire          i_abc  = ir[107];
    wire [1:0]    i_arow = ir[109:108];
    wire          i_cen  = ir[110];
    wire          i_dynsh = ir[111];
    wire [1:0]    i_act  = ir[113:112];
    wire [1:0]    i_jrow = ir[115:114];
    wire is_mv = i_op == OP_MATVEC, is_ew = i_op == OP_EW, is_dot = i_op == OP_DOT;
    wire is_sum = i_op == OP_SUM || i_op == OP_SUMSQ;

    // ---------------- control ----------------
    reg [2:0] st; reg [9:0] ci; reg [11:0] cn; reg [1:0] ph, row; reg [4:0] drain; reg hdr_next;
    reg [CW-1:0] cand, t1cand;                    // candidate being loaded or stored
    wire cand_last = cand == C - 1;
    wire run = st == S_RUN;
    wire ph_last = (ph == 2'd0) ? (is_dot ? 1'b0 : !(is_ew && (i_bsel == 2'd0 || i_cen)))
                 : (ph == 2'd1) ? (is_dot ? 1'b1 : !(i_bsel == 2'd0 && i_cen)) : 1'b1;
    wire ph_isB = (ph == 2'd1) && (is_dot || (is_ew && i_bsel == 2'd0));
    wire ph_isC = is_ew && i_cen && ((ph == 2'd2) || (ph == 2'd1 && i_bsel != 2'd0));
    wire iss_hdr = run && is_mv && hdr_next;
    wire iss_word = run && (is_mv ? !hdr_next : (is_ew || is_dot || is_sum));
    wire iss_fire = iss_word && ph_last;
    wire iss_needw = run && is_mv;
    wire iss_needd = run && i_op == OP_LOAD;
    wire iss_store = run && i_op == OP_STORE;
    wire word_last = ci == i_nw - 10'd1;
    wire [AW-1:0] iss_addr = ((ph_isB ? i_b : ph_isC ? i_c : i_a) + {3'd0, ci});
    assign en = !((iss_needw && !w_valid) || (iss_needd && !d_valid) || (o_valid && !o_ready));
    assign w_ready = iss_needw && !(o_valid && !o_ready);
    assign d_ready = iss_needd && !(o_valid && !o_ready);
    assign busy = st != S_IDLE && st != S_DONE;

    reg sc_start; wire [C-1:0] sc_done_c; wire sc_done = sc_done_c[0];   // every candidate's unit takes the same cycles

    assign op_done = en && ((st == S_DRAIN && drain == 5'd0) || (st == S_SCAL && sc_done));

    // tag pipeline: index = stage
    reg [10:1] tv, thdr, tfirst, tlast;
    reg [9:0] twidx [1:4];
    reg t1A, t1B, t1C, t1store;
    reg [L*W-1:0] wq0, wq1;
    reg [45:0] h3, h4, h5, h6;

    always @(posedge clk) begin
        if (rst) begin
            st <= S_IDLE; done <= 1'b0; pc <= 0; cyc_active <= 0; mac_count <= 0; sc_start <= 1'b0;
            tv <= 0; thdr <= 0; tfirst <= 0; tlast <= 0; t1A <= 0; t1B <= 0; t1C <= 0; t1store <= 0;
        end else if (en) begin
            if (busy) cyc_active <= cyc_active + 48'd1;
            sc_start <= 1'b0;
            // stage 0 -> 1
            t1A <= iss_word && !ph_isB && !ph_isC; t1B <= iss_word && ph_isB; t1C <= iss_word && ph_isC;
            t1store <= iss_store; t1cand <= cand;
            tv[1] <= iss_fire; thdr[1] <= iss_hdr; tfirst[1] <= iss_fire && ci == 10'd0 && !is_mv; tlast[1] <= iss_fire && word_last && !is_ew;
            twidx[1] <= ci;
            tv[10:2] <= tv[9:1]; thdr[10:2] <= thdr[9:1]; tfirst[10:2] <= tfirst[9:1]; tlast[10:2] <= tlast[9:1];
            twidx[2] <= twidx[1]; twidx[3] <= twidx[2]; twidx[4] <= twidx[3];
            wq0 <= w_data; wq1 <= wq0;
            h3 <= wq1[45:0]; h4 <= h3; h5 <= h4; h6 <= h5;
            if (iss_fire) mac_count <= mac_count + L * R * C;
            case (st)
            S_IDLE: if (start) begin pc <= 0; done <= 1'b0; cyc_active <= 0; mac_count <= 0; st <= S_FETCH; end
            S_FETCH: begin ir <= rom[pc]; st <= S_DEC; end
            S_DEC: begin
                ci <= 0; cn <= 0; ph <= 0; row <= 0; cand <= 0; hdr_next <= 1'b1;
                if (i_op == OP_HALT) begin st <= S_DONE; done <= 1'b1; end
                else if (i_op >= OP_LNMEAN) begin sc_start <= 1'b1; st <= S_SCAL; end
                else st <= S_RUN;
            end
            S_RUN: begin
                if (i_op == OP_LOAD) begin
                    if (word_last) begin
                        ci <= 0;
                        if (row == R-1) begin
                            row <= 0; cand <= cand + 1'b1;
                            if (cand_last) begin drain <= 5'd1; st <= S_DRAIN; end
                        end else row <= row + 2'd1;
                    end
                    else ci <= ci + 10'd1;
                end else if (i_op == OP_STORE) begin
                    if (word_last) begin
                        ci <= 0; cand <= cand + 1'b1;
                        if (cand_last) begin drain <= 5'd2; st <= S_DRAIN; end
                    end else ci <= ci + 10'd1;
                end else if (is_mv) begin
                    if (hdr_next) hdr_next <= 1'b0;
                    else if (word_last) begin
                        ci <= 0; hdr_next <= 1'b1; cn <= cn + 12'd1;
                        if (cn == i_nout - 12'd1) begin drain <= DR_MV; st <= S_DRAIN; end
                    end else ci <= ci + 10'd1;
                end else begin
                    if (!ph_last) ph <= ph + 2'd1;
                    else begin
                        ph <= 0;
                        if (word_last) begin drain <= is_ew ? DR_EW : DR_RED; st <= S_DRAIN; end else ci <= ci + 10'd1;
                    end
                end
            end
            S_DRAIN: if (drain == 5'd0) begin pc <= pc + 1'b1; st <= S_FETCH; end else drain <= drain - 5'd1;
            S_SCAL: if (sc_done) begin pc <= pc + 1'b1; st <= S_FETCH; end
            S_DONE: if (start) begin pc <= 0; done <= 1'b0; cyc_active <= 0; mac_count <= 0; st <= S_FETCH; end
            default: st <= S_IDLE;
            endcase
        end
    end

    // ---------------- datapath ----------------
    wire [L*A-1:0] rqj_c [0:C-1];
    assign o_valid = t1store;
    assign o_data = rqj_c[t1cand];
    reg [9:0] pk_widx; reg [7:0] pk_cnt; reg pk_we;
    reg [5:0] hsh_cur, res_sh;
    reg ew_we; reg [AW-1:0] ew_wa;

    genvar gc, gr, gl, gg;
    generate for (gc = 0; gc < C; gc = gc + 1) begin : g_c
      wire [R*16-1:0] sc_mean; wire [R*18-1:0] sc_rm; wire [R*6-1:0] sc_sh; wire [R*R*18-1:0] sc_p;
      wire [R*48-1:0] accr; wire [R*R*32-1:0] score;
      wm_scalar #(.R(R), .MREC(MREC), .NUM(NUM), .KSH(KSH), .TABLE(TABLE)) u_sc (
          .clk(clk), .rst(rst), .en(en), .start(sc_start), .cmd(i_op[1:0]),
          .accr(accr), .score(score), .eps(i_imm), .mean(sc_mean), .rm(sc_rm), .shv(sc_sh), .p(sc_p), .done(sc_done_c[gc]));
      wire [L*A-1:0] rq [0:R-1];
      wire [L*A-1:0] rq_a = rq[i_arow];
      wire [L*A-1:0] rq_j = rq[i_jrow];
      assign rqj_c[gc] = rq_j;
      for (gr = 0; gr < R; gr = gr + 1) begin : g_row
        reg [L*A-1:0] ra, rb, rc, rcb, ew_wd, pk_word, pk_wd;
        reg signed [16:0] opa [0:L-1];
        reg signed [17:0] opb [0:L-1];
        reg signed [34:0] prod [0:L-1];
        reg signed [39:0] psum [0:L/4-1];
        reg signed [43:0] total;
        reg signed [47:0] acc, res;
        reg signed [15:0] y7;
        reg [47:0] accr_r; reg [31:0] score_r [0:3];
        assign accr[gr*48 +: 48] = accr_r;
        assign score[gr*R*32 +: R*32] = {score_r[2], score_r[1], score_r[0]};
        wire signed [15:0] y9;
        wire signed [15:0] mean_r = sc_mean[gr*16 +: 16];
        wire signed [17:0] bscal = (i_bidx == 2'd0) ? sc_rm[gr*18 +: 18] : (i_bidx == 2'd1) ? sc_p[(gr*R+0)*18 +: 18]
                                 : (i_bidx == 2'd2) ? sc_p[(gr*R+1)*18 +: 18] : sc_p[(gr*R+2)*18 +: 18];
        // elementwise shift is limited to 0..31 (emit.py checks the program); ew_m[k] = bit k+18 of the
        // shifted-out part still matters for overflow. Computed once per row, shared by all lanes.
        wire [4:0] ew_sh = i_dynsh ? sc_sh[gr*6 +: 5] : i_sh[4:0];
        reg [16:0] ew_m; integer mk;
        always @* for (mk = 0; mk < 17; mk = mk + 1) ew_m[mk] = ew_sh <= mk;
        wire [L*A-1:0] ew_y;
        for (gl = 0; gl < L; gl = gl + 1) begin : g_lane
            wire signed [15:0] a_l = ra[gl*A +: A];
            wire signed [16:0] a_s = a_l - (i_presub ? mean_r : 16'sd0);
            wire signed [15:0] b_l = rb[gl*A +: A];
            wire signed [W-1:0] w_l = wq1[gl*W +: W];
            wire signed [17:0] b_s = is_mv ? w_l : (i_bsel == 2'd0) ? b_l : (i_bsel == 2'd1) ? bscal
                                   : (i_bsel == 2'd2) ? $signed(i_imm) : a_s;
            // rnd(prod, sh) + c, saturated to 16 bits. Only a 19-bit window of the shifted product is built
            // (largest shift first so unused bits are never made); anything above it is an overflow flag.
            wire        p_sg = prod[gl][34];
            wire [35:0] x0 = {prod[gl], 1'b0};
            wire [33:0] x1 = ew_sh[4] ? {{14{p_sg}}, x0[35:16]} : x0[33:0];
            wire [25:0] x2 = ew_sh[3] ? x1[33:8] : x1[25:0];
            wire [21:0] x3 = ew_sh[2] ? x2[25:4] : x2[21:0];
            wire [19:0] x4 = ew_sh[1] ? x3[21:2] : x3[19:0];
            wire [18:0] x5 = ew_sh[0] ? x4[19:1] : x4[18:0];
            wire        big = |((prod[gl][33:17] ^ {17{p_sg}}) & ew_m);
            wire signed [15:0] c_l = rcb[gl*A +: A];
            wire signed [19:0] ysum = $signed(x5[18:1]) + (i_cen ? c_l : 16'sd0) + $signed({19'd0, x5[0]});
            wire        y_hi = big ? !p_sg : (!ysum[19] && ysum[18:15] != 4'b0000);
            wire        y_lo = big ?  p_sg : ( ysum[19] && ysum[18:15] != 4'b1111);
            assign ew_y[gl*A +: A] = y_hi ? 16'sd32767 : y_lo ? -16'sd32768 : ysum[15:0];
            always @(posedge clk) if (en) begin
                opa[gl] <= a_s; opb[gl] <= b_s;
                prod[gl] <= opa[gl] * opb[gl];
            end
        end
        for (gg = 0; gg < L/4; gg = gg + 1) begin : g_ps
            always @(posedge clk) if (en) psum[gg] <= prod[4*gg] + prod[4*gg+1] + prod[4*gg+2] + prod[4*gg+3];
        end
        reg signed [43:0] tot_c; integer ti;
        always @* begin tot_c = 44'sd0; for (ti = 0; ti < L/4; ti = ti + 1) tot_c = tot_c + psum[ti]; end
        wire signed [47:0] acc_next = thdr[6] ? $signed({{8{h6[39]}}, h6[39:0]}) : ((tfirst[6] ? 48'sd0 : acc) + total);
        wire signed [48:0] rs1 = $signed({res, 1'b0}) >>> res_sh;
        wire signed [48:0] yfull = (rs1 >>> 1) + $signed({48'd0, rs1[0]});
        wire [L*A-1:0] pk_next = {y9, pk_word[L*A-1:A]};
        always @(posedge clk) if (en) begin
            if (t1A) ra <= i_abc ? rq_a : rq[gr];
            if (t1B) rb <= is_dot ? rq_j : rq[gr];
            if (t1C) rc <= rq[gr];
            rcb <= rc;
            ew_wd <= ew_y;
            total <= tot_c;
            if (thdr[6] || tv[6]) acc <= acc_next;
            if (tv[6] && tlast[6]) res <= acc_next;
            y7 <= (yfull > 49'sd32767) ? 16'sd32767 : (yfull < -49'sd32768) ? -16'sd32768 : yfull[15:0];
            if (tlast[7] && is_sum) accr_r <= res;
            if (tlast[7] && is_dot) score_r[i_jrow] <= yfull[31:0];
            if (tlast[10] && is_mv) begin pk_word <= pk_next; pk_wd <= pk_next; end
        end
        wm_act #(.TABLE(TABLE)) u_act (.clk(clk), .en(en), .fn(i_act), .v(y7), .y(y9));
        wire load_we = iss_needd && en && row == gr && cand == gc;
        wire m_we = load_we || (en && (ew_we || pk_we));
        wire [AW-1:0] m_wa = load_we ? (i_dst + {3'd0, ci}) : ew_we ? ew_wa : (i_dst + {3'd0, pk_widx});
        wire [L*A-1:0] m_wd = load_we ? d_data : ew_we ? ew_wd : pk_wd;
        wm_vmem #(.DW(L*A), .AW(MAW)) u_mem (.clk(clk), .re(en), .ra(iss_addr[MAW-1:0]), .rq(rq[gr]),
                                             .we(m_we), .wa(m_wa[MAW-1:0]), .wd(m_wd));
      end
    end endgenerate

    always @(posedge clk) begin
        if (rst) begin ew_we <= 0; pk_we <= 0; pk_cnt <= 0; pk_widx <= 0; end
        else if (en) begin
            ew_we <= tv[4] && is_ew; ew_wa <= i_dst + {3'd0, twidx[4]};
            if (thdr[6]) hsh_cur <= h6[45:40];
            if (tv[6] && tlast[6]) res_sh <= is_mv ? hsh_cur : i_sh;
            pk_we <= 1'b0;
            if (st == S_DEC) begin pk_cnt <= 0; pk_widx <= 0; end
            else begin
                if (pk_we) pk_widx <= pk_widx + 10'd1;
                if (tlast[10] && is_mv) begin
                    if (pk_cnt == L-1) begin pk_cnt <= 0; pk_we <= 1'b1; end else pk_cnt <= pk_cnt + 8'd1;
                end
            end
        end
    end
endmodule
`default_nettype wire
