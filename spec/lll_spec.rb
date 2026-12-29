# Only the tester are written by AI

# frozen_string_literal: true

require "matrix"

RSpec.describe Berylll::LLL do
  # LLL.new(basis, gso) / LLL.new(basis, gso, delta) の生成ヘルパー
  # delta がキーワード引数 (delta:) の場合は described_class.new(basis, gso, delta: delta) に変更してください
  def build_lll(basis, delta = :default, gso: nil)
    if gso.nil?
      gso = Berylll::GSO.new(basis)
      gso.compute
    end

    if delta == :default
      described_class.new(basis, gso)
    else
      described_class.new(basis, gso, delta)
    end
  end

  def mu_at(mu, i, j)
    mu.is_a?(Matrix) ? mu[i, j] : mu[i][j]
  end

  def basis_to_matrix(basis)
    Matrix.rows(basis.each.map(&:to_a))
  end

  def expect_close(actual, expected, rel_tol: 1e-9, abs_tol: 1e-10)
    tol = [abs_tol, expected.abs * rel_tol].max
    expect(actual).to be_within(tol).of(expected)
  end

  # GSO の現在状態が basis から一から再計算した GSO と一致することを検証
  def expect_gso_consistent(basis, gso, rel_tol: 1e-7, abs_tol: 1e-8)
    fresh = Berylll::GSO.new(basis)
    fresh.compute

    bb = gso.get_bb
    mu = gso.get_mu
    fresh_bb = fresh.get_bb
    fresh_mu = fresh.get_mu
    n = fresh_bb.size

    n.times do |i|
      expect_close(bb[i], fresh_bb[i], rel_tol: rel_tol, abs_tol: abs_tol)
      n.times do |j|
        expect_close(mu_at(mu, i, j), mu_at(fresh_mu, i, j), rel_tol: rel_tol, abs_tol: abs_tol)
      end
    end
  end

  # LLL 簡約条件 (サイズ簡約 + Lovász 条件) の検証
  # basis から独立に GSO を再計算して判定するため、GSO 更新バグがあっても見逃さない
  def expect_lll_reduced(basis, delta: 0.99, eta: 0.5, eps: 1e-7)
    gso = Berylll::GSO.new(basis)
    gso.compute
    bb = gso.get_bb
    mu = gso.get_mu
    n = bb.size

    # 1. サイズ簡約条件: |mu_{i,j}| <= eta (0 <= j < i < n)
    (0...n).each do |i|
      expect(bb[i]).to be > 0
      (0...i).each do |j|
        expect(mu_at(mu, i, j).abs).to be <= eta + eps,
          "not size-reduced at (#{i}, #{j}): |mu| = #{mu_at(mu, i, j).abs}"
      end
    end

    # 2. Lovász 条件: delta * B_{k-1} <= B_k + mu_{k, k-1}^2 * B_{k-1} (1 <= k < n)
    (1...n).each do |k|
      lhs = delta * bb[k - 1]
      rhs = bb[k] + (mu_at(mu, k, k - 1)**2) * bb[k - 1]
      tol = eps * [1.0, lhs.abs, rhs.abs].max
      expect(rhs + tol).to be >= lhs,
        "Lovasz condition failed at k=#{k}: lhs=#{lhs}, rhs=#{rhs}"
    end

    # 3. LLL 理論上界: ||b_0||^2 <= alpha^((n-1)/2) * (det L)^(2/n), alpha = 1 / (delta - 1/4)
    if n >= 2 && delta > 0.25
      alpha = 1.0 / (delta - 0.25)
      det_sq = bb.reduce(1.0, :*)
      bound = (alpha**((n - 1) / 2.0)) * (det_sq**(1.0 / n))
      expect(basis.squared_norm(0)).to be <= bound * (1.0 + 1e-6) + 1e-9
    end
  end

  # 整数基底がユニモジュラー変換 (M' = U * M, U in GL_n(Z)) で結ばれ、同一格子を生成することを厳密検証
  # 非正方 (n < m) にも対応: U = (M' M^T)(M M^T)^{-1}
  def expect_same_integer_lattice(orig_matrix, reduced_basis)
    m = orig_matrix.map(&:to_r)
    mp = basis_to_matrix(reduced_basis).map(&:to_r)

    u = (mp * m.transpose) * (m * m.transpose).inverse
    expect(u * m).to eq(mp)
    u.each do |entry|
      expect(entry.denominator).to eq(1), "non-integer unimodular entry: #{entry}"
    end
    expect(u.determinant.abs).to eq(1)
  end

  # 対角非ゼロの下三角行列に基本行操作を施した厳密に一次独立なランダム基底
  def random_full_rank_matrix(rng, rank, dim, bound: 20)
    rows = Array.new(rank) do |i|
      Array.new(dim) do |j|
        if j == i
          sign = rng.rand(2).zero? ? 1 : -1
          sign * rng.rand(1..bound)
        elsif j < i || j >= rank
          rng.rand(-bound..bound)
        else
          0
        end
      end
    end

    (rank * 2).times do
      src = rng.rand(0...rank)
      dst = rng.rand(0...rank)
      next if src == dst

      coeff = [-3, -2, -1, 1, 2, 3].sample(random: rng)
      dim.times { |c| rows[dst][c] += coeff * rows[src][c] }
    end

    Matrix.rows(rows.shuffle(random: rng))
  end

  # ランダムなユニモジュラー行列 U (det = ±1) を生成して基底を悪化させるヘルパー
  def random_unimodular_matrix(rng, n, steps: 20)
    rows = Array.new(n) { |i| Array.new(n) { |j| i == j ? 1 : 0 } }
    steps.times do
      i = rng.rand(0...n)
      j = (i + rng.rand(1...n)) % n
      q = [-2, -1, 1, 2].sample(random: rng)
      n.times { |c| rows[i][c] += q * rows[j][c] }
    end
    Matrix.rows(rows)
  end

  # LLL ポテンシャルの対数: log(prod_{i=0}^{n-1} B_i^{n - i})
  def log_potential(bb)
    n = bb.size
    bb.each_with_index.sum { |b, i| (n - i) * Math.log(b) }
  end

  describe "GSO の事前 compute 必須制約" do
    let(:sample_matrix) do
      Matrix[
        [1, 1, 1],
        [-1, 0, 2],
        [3, 5, 6]
      ]
    end

    it "compute 未実行の GSO で reduce を実行すると例外を発生させ、Basis を変更しない" do
      basis = Berylll::Basis.new(sample_matrix)
      uncomputed_gso = Berylll::GSO.new(basis)

      # initialize 時点・reduce 時点のどちらで検証していても例外を検出する
      # initialize 時点で必ず例外にする仕様を固定したい場合は .reduce を外してください
      expect { described_class.new(basis, uncomputed_gso).reduce }.to raise_error(StandardError)
      expect(basis_to_matrix(basis)).to eq(sample_matrix)
    end

    it "compute 未実行の GSO で each を実行すると例外を発生させ、Basis を変更しない" do
      basis = Berylll::Basis.new(sample_matrix)
      uncomputed_gso = Berylll::GSO.new(basis)

      expect { described_class.new(basis, uncomputed_gso).each { |_b, _g| nil } }.to raise_error(StandardError)
      expect(basis_to_matrix(basis)).to eq(sample_matrix)
    end

    it "事前計算済みの GSO をそのまま利用し、reduce 内部から gso.compute を呼び直さない" do
      # 補足: 精度回復等で内部から compute を再実行する設計にする場合はこのテストを削除してください
      basis = Berylll::Basis.new(sample_matrix)
      gso = Berylll::GSO.new(basis)
      gso.compute
      allow(gso).to receive(:compute).and_call_original

      described_class.new(basis, gso, 0.99).reduce

      expect(gso).not_to have_received(:compute)
      expect_lll_reduced(basis, delta: 0.99)
      expect_gso_consistent(basis, gso)
    end
  end

  describe "#reduce" do
    context "基本ケース・古典的ベンチマーク" do
      it "delta を省略した 2 引数 (basis, gso) で簡約でき、渡した gso も最新状態に更新される" do
        orig = Matrix[
          [1, 1, 1],
          [-1, 0, 2],
          [3, 5, 6]
        ]
        basis = Berylll::Basis.new(orig)
        gso = Berylll::GSO.new(basis)
        gso.compute
        lll = described_class.new(basis, gso)

        lll.reduce

        # デフォルト delta が 0.75 以上 (0.75 や 0.99 等) であることを想定
        expect_lll_reduced(basis, delta: 0.75)
        expect_gso_consistent(basis, gso)
        expect_same_integer_lattice(orig, basis)
      end

      it "1x1 の最小基底でエラーなく終了し、基底と GSO を保持する" do
        orig = Matrix[[-7]]
        basis = Berylll::Basis.new(orig)
        gso = Berylll::GSO.new(basis)
        gso.compute
        lll = build_lll(basis, 0.99, gso: gso)

        lll.reduce

        expect(basis[0]).to eq(Vector[-7])
        expect_lll_reduced(basis, delta: 0.99)
        expect_gso_consistent(basis, gso)
      end

      it "すでに直交かつ LLL 簡約済みの基底で簡約条件と同一格子を保つ" do
        orig = Matrix[
          [1, 0, 0],
          [0, 2, 0],
          [0, 0, 3]
        ]
        basis = Berylll::Basis.new(orig)
        gso = Berylll::GSO.new(basis)
        gso.compute
        lll = build_lll(basis, 0.99, gso: gso)

        lll.reduce

        expect_lll_reduced(basis, delta: 0.99)
        expect_gso_consistent(basis, gso)
        expect_same_integer_lattice(orig, basis)
        expect(basis.squared_norm(0)).to eq(1)
        expect(basis.squared_norm(1)).to eq(4)
        expect(basis.squared_norm(2)).to eq(9)
      end

      it "2x2 のサイズ簡約のみで済む基底を正しく簡約する" do
        orig = Matrix[
          [1, 0],
          [100, 1]
        ]
        basis = Berylll::Basis.new(orig)
        gso = Berylll::GSO.new(basis)
        gso.compute
        lll = build_lll(basis, 0.99, gso: gso)

        lll.reduce

        expect_lll_reduced(basis, delta: 0.99)
        expect_gso_consistent(basis, gso)
        expect_same_integer_lattice(orig, basis)
        expect(basis.squared_norm(0)).to eq(1)
        expect(basis.squared_norm(1)).to eq(1)
      end

      it "2x2 のフィボナッチ型悪化基底で最短ベクトル (長さ 1) を復元する" do
        # [[F_14, F_15], [F_15, F_16]] は det = -1 で Z^2 と同一格子
        orig = Matrix[
          [377, 610],
          [610, 987]
        ]
        basis = Berylll::Basis.new(orig)
        gso = Berylll::GSO.new(basis)
        gso.compute
        lll = build_lll(basis, 0.99, gso: gso)

        lll.reduce

        expect_lll_reduced(basis, delta: 0.99)
        expect_gso_consistent(basis, gso)
        expect_same_integer_lattice(orig, basis)
        expect(basis.squared_norm(0)).to eq(1)
        expect(basis.squared_norm(1)).to eq(1)
      end

      it "3x3 の古典的例題 ([[1,1,1],[-1,0,2],[3,5,6]]) を簡約する" do
        # 格子体積 3、最短非ゼロベクトルは ±(0, 1, 0) (二乗ノルム 1)
        orig = Matrix[
          [1, 1, 1],
          [-1, 0, 2],
          [3, 5, 6]
        ]
        basis = Berylll::Basis.new(orig)
        gso = Berylll::GSO.new(basis)
        gso.compute
        lll = build_lll(basis, 0.75, gso: gso)

        lll.reduce

        expect_lll_reduced(basis, delta: 0.75)
        expect_gso_consistent(basis, gso)
        expect_same_integer_lattice(orig, basis)
        expect(basis.squared_norm(0)).to eq(1)
        expect(basis.squared_norm(1)).to eq(2)
        expect(basis.squared_norm(2)).to eq(5)
      end

      it "4x4 の有名な LLL ベンチマーク基底を簡約し、第一ベクトルが大幅に短くなる" do
        orig = Matrix[
          [1, 9, 1, 2],
          [1, 8, 8, 3],
          [7, 4, 5, 1],
          [2, 6, 7, 1]
        ]
        basis = Berylll::Basis.new(orig)
        norm0_before = basis.squared_norm(0)
        gso = Berylll::GSO.new(basis)
        gso.compute
        lll = build_lll(basis, 0.99, gso: gso)

        lll.reduce

        expect_lll_reduced(basis, delta: 0.99)
        expect_gso_consistent(basis, gso)
        expect_same_integer_lattice(orig, basis)
        expect(basis.squared_norm(0)).to be < norm0_before
      end

      it "非正方 (ランク < 環境次元, 3x6) の長方基底を正しく簡約する" do
        orig = Matrix[
          [1, 2, 0, -1, 3, 1],
          [5, 11, 1, -4, 14, 5],
          [-3, -7, 2, 4, -8, -2]
        ]
        basis = Berylll::Basis.new(orig)
        gso = Berylll::GSO.new(basis)
        gso.compute
        lll = build_lll(basis, 0.99, gso: gso)

        lll.reduce

        expect_lll_reduced(basis, delta: 0.99)
        expect_gso_consistent(basis, gso)
        expect_same_integer_lattice(orig, basis)
      end

      it "Float 要素・Rational 要素の基底でも LLL 簡約条件と体積保存を満たす" do
        orig_f = Matrix[
          [1.5, 3.25, -0.5],
          [4.25, 9.5, -1.25],
          [-2.75, -6.0, 2.5]
        ]
        basis_f = Berylll::Basis.new(orig_f)
        gso_f = Berylll::GSO.new(basis_f)
        gso_f.compute
        det_f_before = orig_f.determinant.abs
        build_lll(basis_f, 0.99, gso: gso_f).reduce

        expect_lll_reduced(basis_f, delta: 0.99)
        expect_gso_consistent(basis_f, gso_f)
        expect_close(basis_to_matrix(basis_f).determinant.abs, det_f_before, rel_tol: 1e-8)

        orig_r = Matrix[
          [Rational(1, 2), Rational(5, 3)],
          [Rational(3, 2), Rational(16, 3)]
        ]
        basis_r = Berylll::Basis.new(orig_r)
        gso_r = Berylll::GSO.new(basis_r)
        gso_r.compute
        det_r_before = orig_r.determinant.abs
        build_lll(basis_r, 0.99, gso: gso_r).reduce

        expect_lll_reduced(basis_r, delta: 0.99)
        expect_gso_consistent(basis_r, gso_r)
        expect_close(basis_to_matrix(basis_r).determinant.abs, det_r_before, rel_tol: 1e-8)
      end
    end

    context "パラメータ delta・冪等性・ユニモジュラー復元・高次元・ランダム" do
      it "複数の delta (0.5, 0.75, 0.99) でそれぞれの Lovász 条件を満たす" do
        orig = Matrix[
          [19, 2, 32, 46],
          [15, 42, 11, 0],
          [40, 17, 23, 5],
          [12, 31, 9, 28]
        ]

        [0.5, 0.75, 0.99].each do |delta|
          basis = Berylll::Basis.new(orig)
          gso = Berylll::GSO.new(basis)
          gso.compute
          build_lll(basis, delta, gso: gso).reduce

          expect_lll_reduced(basis, delta: delta)
          expect_gso_consistent(basis, gso)
          expect_same_integer_lattice(orig, basis)
        end
      end

      it "reduce を 2 回適用しても簡約条件と格子を保ち、状態が安定している (冪等性)" do
        orig = Matrix[
          [1, 1, 1],
          [-1, 0, 2],
          [3, 5, 6]
        ]
        basis = Berylll::Basis.new(orig)
        gso = Berylll::GSO.new(basis)
        gso.compute

        build_lll(basis, 0.99, gso: gso).reduce
        after_first = basis_to_matrix(basis)

        build_lll(basis, 0.99, gso: gso).reduce
        after_second = basis_to_matrix(basis)

        expect(after_second).to eq(after_first)
        expect_lll_reduced(basis, delta: 0.99)
        expect_gso_consistent(basis, gso)
      end

      it "直交短基底をユニモジュラー変換で強く歪めた 5x5 基底から元の短さを復元する" do
        rng = Random.new(42)
        short = Matrix.diagonal(1, 2, 3, 4, 5)
        u = random_unimodular_matrix(rng, 5, steps: 25)
        distorted = u * short

        basis = Berylll::Basis.new(distorted)
        gso = Berylll::GSO.new(basis)
        gso.compute
        build_lll(basis, 0.99, gso: gso).reduce

        expect_lll_reduced(basis, delta: 0.99)
        expect_gso_consistent(basis, gso)
        expect_same_integer_lattice(short, basis)
        expect(basis.squared_norm(0)).to eq(1)
      end

      it "12x12 のやや高次元な悪化基底を Float 範囲内で正しく簡約する" do
        rng = Random.new(1234)
        n = 12
        short = Matrix.diagonal(*Array.new(n) { |i| i + 1 })
        u = random_unimodular_matrix(rng, n, steps: 30)
        distorted = u * short

        basis = Berylll::Basis.new(distorted)
        gso = Berylll::GSO.new(basis)
        gso.compute
        build_lll(basis, 0.99, gso: gso).reduce

        expect_lll_reduced(basis, delta: 0.99, eps: 1e-6)
        expect_gso_consistent(basis, gso, rel_tol: 1e-6, abs_tol: 1e-6)
        expect_same_integer_lattice(short, basis)
      end

      it "固定シードのランダムフルランク基底 (正方・非正方) で常に LLL 条件と同一格子を満たす" do
        rng = Random.new(2026)

        20.times do
          rank = rng.rand(2..6)
          dim = rng.rand(rank..9)
          orig = random_full_rank_matrix(rng, rank, dim, bound: 20)
          basis = Berylll::Basis.new(orig)
          gso = Berylll::GSO.new(basis)
          gso.compute

          build_lll(basis, 0.99, gso: gso).reduce

          expect_lll_reduced(basis, delta: 0.99)
          expect_gso_consistent(basis, gso)
          expect_same_integer_lattice(orig, basis)
        end
      end
    end
  end

  describe "#each" do
    let(:sample_matrix) do
      Matrix[
        [1, 1, 1],
        [-1, 0, 2],
        [3, 5, 6]
      ]
    end

    context "イテレーションの振る舞い・不変条件" do
      it "各ステップで渡した (basis, gso) 自体を yield し、全ステップで GSO 整合性と体積保存を保つ" do
        basis = Berylll::Basis.new(sample_matrix)
        gso = Berylll::GSO.new(basis)
        gso.compute
        expected_vol_sq = gso.get_bb.reduce(1.0, :*)

        lll = build_lll(basis, 0.99, gso: gso)

        steps = 0
        lll.each do |b, g|
          steps += 1
          expect(b).to equal(basis)
          expect(g).to equal(gso)

          expect_gso_consistent(b, g)
          expect_close(g.get_bb.reduce(1.0, :*), expected_vol_sq, rel_tol: 1e-7)
          expect_same_integer_lattice(sample_matrix, b)
        end

        expect(steps).to be >= 1
        expect_lll_reduced(basis, delta: 0.99)
      end

      it "各ステップで LLL ポテンシャル D = prod(B_i^(n-i)) が単調非増加である" do
        orig = Matrix[
          [377, 610, 0],
          [610, 987, 19],
          [144, 233, 5]
        ]
        basis = Berylll::Basis.new(orig)
        lll = build_lll(basis, 0.99)

        potentials = []
        lll.each do |_b, g|
          potentials << log_potential(g.get_bb)
        end

        expect(potentials.size).to be >= 2
        potentials.each_cons(2) do |prev_p, curr_p|
          expect(curr_p).to be <= prev_p + 1e-9
        end
        expect(potentials.last).to be < potentials.first
      end

      it "each を最後まで回した最終状態が reduce の結果と完全に一致する" do
        orig = Matrix[
          [1, 9, 1, 2],
          [1, 8, 8, 3],
          [7, 4, 5, 1],
          [2, 6, 7, 1]
        ]

        basis_each = Berylll::Basis.new(orig)
        gso_each = Berylll::GSO.new(basis_each)
        gso_each.compute
        build_lll(basis_each, 0.99, gso: gso_each).each { |_b, _g| nil }

        basis_reduce = Berylll::Basis.new(orig)
        gso_reduce = Berylll::GSO.new(basis_reduce)
        gso_reduce.compute
        build_lll(basis_reduce, 0.99, gso: gso_reduce).reduce

        expect(basis_to_matrix(basis_each)).to eq(basis_to_matrix(basis_reduce))
        expect_gso_consistent(basis_each, gso_each)
        expect_gso_consistent(basis_reduce, gso_reduce)
      end

      it "ブロック内で break すると途中ステップで安全に中断できる" do
        orig = Matrix[
          [377, 610],
          [610, 987]
        ]
        basis_full = Berylll::Basis.new(orig)
        full_steps = 0
        build_lll(basis_full, 0.99).each { full_steps += 1 }

        basis_partial = Berylll::Basis.new(orig)
        seen = 0
        build_lll(basis_partial, 0.99).each do |b, g|
          seen += 1
          expect_gso_consistent(b, g)
          break if seen == 1
        end

        expect(seen).to eq(1)
        expect(full_steps).to be > 1
        expect_same_integer_lattice(orig, basis_partial)
      end

      it "すでに簡約済みの基底や 1x1 基底でも無限ループせず正常終了する" do
        small = Berylll::Basis.new(Matrix[[5]])
        expect { build_lll(small, 0.99).each { |_b, _g| nil } }.not_to raise_error
        expect(small[0]).to eq(Vector[5])

        ortho = Berylll::Basis.new(Matrix.diagonal(1, 2, 3))
        expect { build_lll(ortho, 0.99).each { |_b, _g| nil } }.not_to raise_error
        expect_lll_reduced(ortho, delta: 0.99)
      end
    end
  end

  describe "異常系 (設計方針に応じて例外型を調整)" do
    let(:basis) { Berylll::Basis.new(Matrix[[1, 2], [3, 4]]) }
    let(:gso) do
      g = Berylll::GSO.new(basis)
      g.compute
      g
    end

    it "Basis 以外 (nil / Matrix / Array) を第 1 引数に渡すと例外を発生させる" do
      expect { described_class.new(nil, gso) }.to raise_error(StandardError)
      expect { described_class.new(Matrix[[1, 0], [0, 1]], gso) }.to raise_error(StandardError)
      expect { described_class.new([[1, 0], [0, 1]], gso) }.to raise_error(StandardError)
    end

    it "GSO 以外 (nil / Basis / Matrix / Array) を第 2 引数に渡すと例外を発生させる" do
      expect { described_class.new(basis, nil) }.to raise_error(StandardError)
      expect { described_class.new(basis, basis) }.to raise_error(StandardError)
      expect { described_class.new(basis, Matrix[[1, 0], [0, 1]]) }.to raise_error(StandardError)
      expect { described_class.new(basis, [[1, 0], [0, 1]]) }.to raise_error(StandardError)
    end

    it "範囲外・不正な delta (<= 0.25, > 1, 数値以外, NaN, Infinity) で例外を発生させる" do
      # 補足: delta == 1.0 を禁止する設計なら 1.0 もこの配列に追加してください
      [0.25, 0.2, 0.0, -0.5, 1.01, 2.0, Float::INFINITY, Float::NAN, "0.99", nil].each do |bad_delta|
        expect { described_class.new(basis, gso, bad_delta) }.to raise_error(StandardError),
          "expected error for delta=#{bad_delta.inspect}"
      end
    end
  end
end
