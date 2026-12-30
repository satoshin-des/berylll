# frozen_string_literal: true

require "matrix"

RSpec.describe Berylll::Lagrange do
  def basis_to_matrix(basis)
    Matrix.rows(basis.each.map(&:to_a))
  end

  def expect_close(actual, expected, rel_tol: 1e-9, abs_tol: 1e-10)
    tol = [abs_tol, expected.abs * rel_tol].max
    expect(actual).to be_within(tol).of(expected)
  end

  # Lagrange (Gauss) 簡約条件と Hermite 上界・逐次最小 (lambda_1, lambda_2) の検証
  def expect_lagrange_reduced(basis, eps: 1e-9)
    n0 = basis.squared_norm(0)
    n1 = basis.squared_norm(1)
    dot = basis.inner_product(0, 1)

    expect(n0).to be > 0
    expect(n1).to be > 0

    # 1. ノルム順序条件: ||b_0||^2 <= ||b_1||^2
    expect(n0).to be <= n1 + eps * [1.0, n0.abs, n1.abs].max,
      "norm order failed: ||b_0||^2=#{n0}, ||b_1||^2=#{n1}"

    # 2. サイズ簡約条件: 2 * |<b_0, b_1>| <= ||b_0||^2 (|mu_{1,0}| <= 1/2)
    expect(2.0 * dot.abs).to be <= n0 + eps * [1.0, n0.abs].max,
      "size reduction failed: 2|<b_0, b_1>|=#{2.0 * dot.abs}, ||b_0||^2=#{n0}"

    # 3. 2 次元 Hermite 上界: ||b_0||^2 <= (2 / sqrt(3)) * det(L)
    #    二乗形: ||b_0||^4 <= (4 / 3) * (||b_0||^2 * ||b_1||^2 - <b_0, b_1>^2)
    gram_det = n0 * n1 - (dot**2)
    expect(gram_det).to be > 0
    expect(n0.to_f**2).to be <= (4.0 / 3.0) * gram_det * (1.0 + 1e-9) + eps

    # 4. 逐次最小 (lambda_1, lambda_2) の局所全探索検証
    (-2..2).each do |x|
      (-2..2).each do |y|
        next if x.zero? && y.zero?

        norm_sq = (x * x) * n0 + 2 * x * y * dot + (y * y) * n1
        expect(norm_sq + eps * [1.0, n0.abs].max).to be >= n0
        expect(norm_sq + eps * [1.0, n1.abs].max).to be >= n1 unless y.zero?
      end
    end
  end

  # 整数基底がユニモジュラー変換 (M' = U * M, U in GL_2(Z)) で結ばれ、同一格子を生成することを厳密検証
  # 非正方 (2 x m) にも対応: U = (M' M^T)(M M^T)^{-1}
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

  # 厳密に一次独立な 2 x dim 整数基底を生成
  def random_full_rank_2d_matrix(rng, dim, bound: 20)
    rows = Array.new(2) do |i|
      Array.new(dim) do |j|
        if j == i
          sign = rng.rand(2).zero? ? 1 : -1
          sign * rng.rand(1..bound)
        elsif j < i || j >= 2
          rng.rand(-bound..bound)
        else
          0
        end
      end
    end

    # ユニモジュラー変換で基底を強く歪める
    8.times do
      src = rng.rand(0..1)
      dst = 1 - src
      coeff = [-4, -3, -2, -1, 1, 2, 3, 4].sample(random: rng)
      dim.times { |c| rows[dst][c] += coeff * rows[src][c] }
    end

    Matrix.rows(rows.shuffle(random: rng))
  end

  describe "#reduce" do
    context "基本ケース・境界ケース・古典的ベンチマーク" do
      it "すでに Lagrange 簡約済みの直交基底をそのまま保持する" do
        orig = Matrix[
          [1, 0],
          [0, 2]
        ]
        basis = Berylll::Basis.new(orig)

        described_class.new(basis).reduce

        expect_lagrange_reduced(basis)
        expect_same_integer_lattice(orig, basis)
        expect(basis.squared_norm(0)).to eq(1)
        expect(basis.squared_norm(1)).to eq(4)
      end

      it "降順の直交基底 (||b_0|| > ||b_1||) を交換して昇順にする" do
        orig = Matrix[
          [5, 0],
          [0, 2]
        ]
        basis = Berylll::Basis.new(orig)

        described_class.new(basis).reduce

        expect_lagrange_reduced(basis)
        expect_same_integer_lattice(orig, basis)
        expect(basis.squared_norm(0)).to eq(4)
        expect(basis.squared_norm(1)).to eq(25)
      end

      it "サイズ簡約のみで済む基底を正しく簡約する" do
        orig = Matrix[
          [1, 0],
          [100, 1]
        ]
        basis = Berylll::Basis.new(orig)

        described_class.new(basis).reduce

        expect_lagrange_reduced(basis)
        expect_same_integer_lattice(orig, basis)
        expect(basis.squared_norm(0)).to eq(1)
        expect(basis.squared_norm(1)).to eq(1)
      end

      it "フィボナッチ型悪化基底 (F_14..F_16 および F_21..F_23) から Z^2 の最短基底を復元する" do
        [
          Matrix[[377, 610], [610, 987]],          # det = -1
          Matrix[[10_946, 17_711], [17_711, 28_657]] # det = +1
        ].each do |orig|
          basis = Berylll::Basis.new(orig)
          described_class.new(basis).reduce

          expect_lagrange_reduced(basis)
          expect_same_integer_lattice(orig, basis)
          expect(basis.squared_norm(0)).to eq(1)
          expect(basis.squared_norm(1)).to eq(1)
        end
      end

      it "ちょうど |mu| = 0.5 かつ ||b_0|| == ||b_1|| の境界基底 (正・負) で無限ループせず正常終了する" do
        # ||b_0||^2 = ||b_1||^2 = 2, <b_0, b_1> = ±1 => mu = ±0.5 (round が 1/-1 に丸めてもノルム不変)
        [
          Matrix[[1, 1, 0], [1, 0, 1]],
          Matrix[[1, 1, 0], [-1, 0, 1]]
        ].each do |orig|
          basis = Berylll::Basis.new(orig)
          described_class.new(basis).reduce

          expect_lagrange_reduced(basis)
          expect_same_integer_lattice(orig, basis)
          expect(basis.squared_norm(0)).to eq(2)
          expect(basis.squared_norm(1)).to eq(2)
        end
      end

      it "非正方 (ランク 2 < 環境次元, 2x5) の長方基底を正しく簡約する" do
        # row1 - 5*row0 = (0, 1, 1, 1, -1) (norm^2 = 4), lambda_1^2 = 4, lambda_2^2 = 15
        orig = Matrix[
          [1, 2, -1, 0, 3],
          [5, 11, -4, 1, 14]
        ]
        basis = Berylll::Basis.new(orig)

        described_class.new(basis).reduce

        expect_lagrange_reduced(basis)
        expect_same_integer_lattice(orig, basis)
        expect(basis.squared_norm(0)).to eq(4)
        expect(basis.squared_norm(1)).to eq(15)
      end

      it "Float 要素・Rational 要素の基底でも Lagrange 条件と体積保存を満たす" do
        orig_f = Matrix[
          [3.5, 6.0],
          [1.5, 2.5]
        ]
        basis_f = Berylll::Basis.new(orig_f)
        det_f_before = orig_f.determinant.abs
        described_class.new(basis_f).reduce

        expect_lagrange_reduced(basis_f)
        expect_close(basis_to_matrix(basis_f).determinant.abs, det_f_before, rel_tol: 1e-8)

        orig_r = Matrix[
          [Rational(1, 2), Rational(5, 3)],
          [Rational(3, 2), Rational(16, 3)]
        ]
        basis_r = Berylll::Basis.new(orig_r)
        det_r_before = orig_r.determinant.abs
        described_class.new(basis_r).reduce

        expect_lagrange_reduced(basis_r)
        expect_close(basis_to_matrix(basis_r).determinant.abs, det_r_before, rel_tol: 1e-8)
      end
    end

    context "LLL との差異・冪等性・ランダム検証" do
      it "LLL (delta = 0.99) では停止する基底から厳密な逐次最小 (lambda_1, lambda_2) を得る" do
        # ||b_0||^2 = 40000, ||b_1||^2 = 39929, <b_0, b_1> = 20000 (mu = 0.5)
        # LLL(0.99): 0.99 * 40000 = 39600 <= 39929 のため変化しない
        # Lagrange: lambda_1^2 = lambda_2^2 = 39929 まで厳密に簡約する
        orig = Matrix[
          [200, 0],
          [100, 173]
        ]

        basis_lll = Berylll::Basis.new(orig)
        gso_lll = Berylll::GSO.new(basis_lll)
        gso_lll.compute
        Berylll::LLL.new(basis_lll, gso_lll, 0.99).reduce
        expect(basis_lll.squared_norm(0)).to eq(40_000)

        basis_lag = Berylll::Basis.new(orig)
        described_class.new(basis_lag).reduce

        expect_lagrange_reduced(basis_lag)
        expect_same_integer_lattice(orig, basis_lag)
        expect(basis_lag.squared_norm(0)).to eq(39_929)
        expect(basis_lag.squared_norm(1)).to eq(39_929)
      end

      it "reduce を 2 回適用しても基底と簡約条件が安定している (冪等性)" do
        orig = Matrix[
          [377, 610],
          [610, 987]
        ]
        basis = Berylll::Basis.new(orig)

        described_class.new(basis).reduce
        after_first = basis_to_matrix(basis)

        described_class.new(basis).reduce
        after_second = basis_to_matrix(basis)

        expect(after_second).to eq(after_first)
        expect_lagrange_reduced(basis)
      end

      it "固定シードのランダム 2 次元基底 (正方・非正方) で常に Lagrange 条件・同一格子・最短性を満たす" do
        rng = Random.new(2026)

        40.times do
          dim = rng.rand(2..8)
          orig = random_full_rank_2d_matrix(rng, dim, bound: 20)
          basis = Berylll::Basis.new(orig)

          described_class.new(basis).reduce

          expect_lagrange_reduced(basis)
          expect_same_integer_lattice(orig, basis)
        end
      end
    end
  end

  describe "#each" do
    let(:fibonacci_matrix) do
      Matrix[
        [377, 610],
        [610, 987]
      ]
    end

    context "イテレーションの振る舞い・不変条件" do
      it "各ステップで渡した basis 自体を yield し、同一格子保存とノルム和の単調非増加性を保つ" do
        basis = Berylll::Basis.new(fibonacci_matrix)
        initial_sum = basis.squared_norm(0) + basis.squared_norm(1)

        norm_sums = []
        described_class.new(basis).each do |b|
          expect(b).to equal(basis)
          expect_same_integer_lattice(fibonacci_matrix, b)
          norm_sums << (b.squared_norm(0) + b.squared_norm(1))
        end

        expect(norm_sums.size).to be >= 2
        norm_sums.each_cons(2) do |prev_sum, curr_sum|
          expect(curr_sum).to be <= prev_sum + 1e-9
        end
        expect(norm_sums.last).to be < initial_sum
        expect_lagrange_reduced(basis)
      end

      it "each を最後まで回した最終状態が reduce の結果と完全に一致する" do
        orig = Matrix[
          [10_946, 17_711],
          [17_711, 28_657]
        ]

        basis_each = Berylll::Basis.new(orig)
        described_class.new(basis_each).each { |_b| nil }

        basis_reduce = Berylll::Basis.new(orig)
        described_class.new(basis_reduce).reduce

        expect(basis_to_matrix(basis_each)).to eq(basis_to_matrix(basis_reduce))
      end

      it "ブロック内で break すると途中ステップで安全に中断でき、格子が壊れない" do
        basis_full = Berylll::Basis.new(fibonacci_matrix)
        full_steps = 0
        described_class.new(basis_full).each { full_steps += 1 }

        basis_partial = Berylll::Basis.new(fibonacci_matrix)
        seen = 0
        described_class.new(basis_partial).each do |b|
          seen += 1
          expect(b).to equal(basis_partial)
          break if seen == 1
        end

        expect(seen).to eq(1)
        expect(full_steps).to be > 1
        expect_same_integer_lattice(fibonacci_matrix, basis_partial)
      end

      it "すでに簡約済みの基底でも無限ループせず正常終了する" do
        basis = Berylll::Basis.new(Matrix[[1, 0], [0, 2]])
        expect { described_class.new(basis).each { |_b| nil } }.not_to raise_error
        expect_lagrange_reduced(basis)
      end
    end
  end

  describe "異常系 (設計方針に応じて例外型を調整)" do
    it "Basis 以外 (nil / Matrix / Array) を渡すと例外を発生させる" do
      expect { described_class.new(nil) }.to raise_error(StandardError)
      expect { described_class.new(Matrix[[1, 0], [0, 1]]) }.to raise_error(StandardError)
      expect { described_class.new([[1, 0], [0, 1]]) }.to raise_error(StandardError)
    end

    it "ランクが 2 以外の Basis (1x1, 3x3, 4x4) を渡すと例外を発生させる" do
      basis_1d = Berylll::Basis.new(Matrix[[5]])
      basis_3d = Berylll::Basis.new(Matrix.identity(3))
      basis_4d = Berylll::Basis.new(Matrix.identity(4))

      expect { described_class.new(basis_1d) }.to raise_error(StandardError)
      expect { described_class.new(basis_3d) }.to raise_error(StandardError)
      expect { described_class.new(basis_4d) }.to raise_error(StandardError)
    end
  end
end
