# Only the tester are written by AI

# frozen_string_literal: true

require "matrix"

RSpec.describe Berylll::GSO do
  # get_mu が Array<Array> / Matrix のどちらを返しても要素参照できるヘルパー
  def mu_at(mu, i, j)
    mu.is_a?(Matrix) ? mu[i, j] : mu[i][j]
  end

  # 相対・絶対誤差で比較するヘルパー
  def expect_close(actual, expected, rel_tol: 1e-10, abs_tol: 1e-12)
    tol = [abs_tol, expected.abs * rel_tol].max
    expect(actual).to be_within(tol).of(expected)
  end

  # 既知の単位下三角行列 L と対角非ゼロの対角行列 D から M = L * D を生成する
  # 理論上の厳密解は常に mu = L, B_i = d_i^2 となる
  def build_ld_basis(lower_unit_rows, diag)
    n = diag.size
    rows = Array.new(n) do |i|
      Array.new(n) do |j|
        if j <= i
          lower_unit_rows[i][j] * diag[j]
        else
          0
        end
      end
    end
    Berylll::Basis.new(Matrix.rows(rows))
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

    rank.times do |src|
      dst = rng.rand(0...rank)
      next if src == dst

      coeff = [-2, -1, 1, 2].sample(random: rng)
      dim.times { |c| rows[dst][c] += coeff * rows[src][c] }
    end

    Matrix.rows(rows.shuffle(random: rng))
  end

  # GSO の必要十分条件: グラム行列 G_{i,k} = <b_i, b_k> = sum_{j=0}^{min(i,k)} mu_{i,j} * mu_{k,j} * B_j
  def verify_gram_reconstruction(basis, bb, mu, rank, rel_tol: 1e-9, abs_tol: 1e-10)
    (0...rank).each do |i|
      expect(bb[i]).to be > 0
      expect(bb[i]).to be <= basis.squared_norm(i) + abs_tol
      expect_close(mu_at(mu, i, i), 1, rel_tol: rel_tol, abs_tol: abs_tol)

      ((i + 1)...rank).each do |j|
        expect_close(mu_at(mu, i, j), 0, rel_tol: rel_tol, abs_tol: abs_tol)
      end

      (0...rank).each do |k|
        reconstructed = (0..[i, k].min).sum do |j|
          mu_at(mu, i, j) * mu_at(mu, k, j) * bb[j]
        end
        expect_close(reconstructed, basis.inner_product(i, k), rel_tol: rel_tol, abs_tol: abs_tol)
      end
    end
  end

  describe "#initialize / #compute のライフサイクル" do
    let(:basis) { Berylll::Basis.new(Matrix[[3, 1], [2, 2]]) }

    it "initialize 時点では計算を実行しない" do
      allow(basis).to receive(:inner_product).and_call_original
      allow(basis).to receive(:squared_norm).and_call_original

      described_class.new(basis)

      expect(basis).not_to have_received(:inner_product)
      expect(basis).not_to have_received(:squared_norm)
    end

    # compute 前の get_bb / get_mu の仕様に応じて調整 (nil / 空配列 / 例外)
    it "compute を呼ぶ前は計算済みデータを返さない" do
      gso = described_class.new(basis)

      expect(gso.get_bb).to be_nil.or be_empty
      expect(gso.get_mu).to be_nil.or be_empty
    end

    it "compute を複数回呼んでも同じ結果を返す (冪等性)" do
      gso = described_class.new(basis)
      gso.compute
      first_bb = gso.get_bb.dup
      first_mu = gso.get_mu.dup

      gso.compute

      expect(gso.get_bb).to eq(first_bb)
      expect(gso.get_mu).to eq(first_mu)
    end

    it "基底を swap した後に再度 compute すると新しい基底に対する GSO に更新される" do
      gso = described_class.new(basis)
      gso.compute

      basis.swap(0, 1) # b0 = (2, 2), b1 = (3, 1)
      gso.compute

      bb = gso.get_bb
      mu = gso.get_mu

      # b0* = (2, 2) => B0 = 8
      # mu_{1,0} = (6 + 2) / 8 = 1
      # b1* = (3, 1) - 1*(2, 2) = (1, -1) => B1 = 2
      expect_close(bb[0], 8)
      expect_close(bb[1], 2)
      expect_close(mu_at(mu, 1, 0), 1)
      verify_gram_reconstruction(basis, bb, mu, 2)
    end

    it "基底を deep_insertion した後に再度 compute すると体積保存とグラム復元が成り立つ" do
      mat = Matrix[
        [1, 1, 1],
        [-1, 0, 2],
        [3, 5, 6]
      ]
      b = Berylll::Basis.new(mat)
      gso = described_class.new(b)
      gso.compute
      vol_sq_before = gso.get_bb.reduce(1, :*)

      b.deep_insertion(0, 2)
      gso.compute

      bb = gso.get_bb
      mu = gso.get_mu
      vol_sq_after = bb.reduce(1, :*)

      expect_close(vol_sq_after, vol_sq_before)
      verify_gram_reconstruction(b, bb, mu, 3)
    end

    it "compute は元の Basis の内容を変更しない" do
      raw = Matrix[[3, 1], [2, 2]]
      b = Berylll::Basis.new(raw)
      gso = described_class.new(b)
      gso.compute

      expect(b[0]).to eq(Vector[3, 1])
      expect(b[1]).to eq(Vector[2, 2])
    end
  end

  describe "#compute / #get_bb / #get_mu: 厳密解のある基本ケース" do
    it "1x1 の最小基底を正しく計算する" do
      basis = Berylll::Basis.new(Matrix[[-7]])
      gso = described_class.new(basis)
      gso.compute

      bb = gso.get_bb
      mu = gso.get_mu

      expect_close(bb[0], 49)
      expect_close(mu_at(mu, 0, 0), 1)
    end

    it "2x2 整数基底で B と mu を正しく計算する" do
      # det = 4, B = [10, 8/5], mu_{1,0} = 4/5
      basis = Berylll::Basis.new(Matrix[[3, 1], [2, 2]])
      gso = described_class.new(basis)
      gso.compute

      bb = gso.get_bb
      mu = gso.get_mu

      aggregate_failures do
        expect_close(bb[0], 10)
        expect_close(bb[1], Rational(8, 5))
        expect_close(mu_at(mu, 0, 0), 1)
        expect_close(mu_at(mu, 0, 1), 0)
        expect_close(mu_at(mu, 1, 0), Rational(4, 5))
        expect_close(mu_at(mu, 1, 1), 1)
      end
    end

    it "3x3 整数基底 (正の mu) で B と mu を正しく計算する" do
      # det = -3, B = [3, 14/3, 9/14]
      # mu_{1,0} = 1/3, mu_{2,0} = 14/3, mu_{2,1} = 13/14
      basis = Berylll::Basis.new(
        Matrix[
          [1, 1, 1],
          [-1, 0, 2],
          [3, 5, 6]
        ]
      )
      gso = described_class.new(basis)
      gso.compute

      bb = gso.get_bb
      mu = gso.get_mu

      aggregate_failures do
        expect_close(bb[0], 3)
        expect_close(bb[1], Rational(14, 3))
        expect_close(bb[2], Rational(9, 14))
        expect_close(mu_at(mu, 1, 0), Rational(1, 3))
        expect_close(mu_at(mu, 2, 0), Rational(14, 3))
        expect_close(mu_at(mu, 2, 1), Rational(13, 14))
        expect_close(bb.reduce(1, :*), 9) # (det)^2 = (-3)^2 = 9
      end
    end

    it "3x3 整数基底 (負の mu を含む) で符号を正しく計算する" do
      # det = 9, B = [5, 14/5, 81/14]
      # mu_{1,0} = -4/5, mu_{2,0} = -6/5, mu_{2,1} = 1/14
      basis = Berylll::Basis.new(
        Matrix[
          [1, 2, 0],
          [-2, -1, 1],
          [0, -3, 2]
        ]
      )
      gso = described_class.new(basis)
      gso.compute

      bb = gso.get_bb
      mu = gso.get_mu

      aggregate_failures do
        expect_close(bb[0], 5)
        expect_close(bb[1], Rational(14, 5))
        expect_close(bb[2], Rational(81, 14))
        expect_close(mu_at(mu, 1, 0), Rational(-4, 5))
        expect_close(mu_at(mu, 2, 0), Rational(-6, 5))
        expect_close(mu_at(mu, 2, 1), Rational(1, 14))
      end
    end

    it "直交基底では mu が単位行列となり B_i が元の二乗ノルムと一致する" do
      basis = Berylll::Basis.new(
        Matrix[
          [1, 2, -1],
          [2, 0, 2],
          [4, -4, -4]
        ]
      )
      gso = described_class.new(basis)
      gso.compute

      bb = gso.get_bb
      mu = gso.get_mu

      expect_close(bb[0], 6)
      expect_close(bb[1], 8)
      expect_close(bb[2], 48)
      (0...3).each do |i|
        (0...3).each do |j|
          expect_close(mu_at(mu, i, j), i == j ? 1 : 0)
        end
      end
    end

    it "非正方 (ランク < 環境次元, 2x5) の長方基底を正しく計算する" do
      # B = [6, 100/3], mu_{1,0} = 1/3
      basis = Berylll::Basis.new(
        Matrix[
          [1, 0, 2, 0, -1],
          [2, 3, 1, 4, 2]
        ]
      )
      gso = described_class.new(basis)
      gso.compute

      bb = gso.get_bb
      mu = gso.get_mu

      expect_close(bb[0], 6)
      expect_close(bb[1], Rational(100, 3))
      expect_close(mu_at(mu, 1, 0), Rational(1, 3))
      verify_gram_reconstruction(basis, bb, mu, 2)
    end

    it "既知の M = L * D 構成で厳密に mu = L, B_i = d_i^2 を復元する" do
      lower = [
        [1, 0, 0, 0],
        [-3, 1, 0, 0],
        [5, -2, 1, 0],
        [-1, 4, -7, 1]
      ]
      diag = [2, -3, 5, -7]
      basis = build_ld_basis(lower, diag)

      gso = described_class.new(basis)
      gso.compute

      bb = gso.get_bb
      mu = gso.get_mu

      4.times do |i|
        expect_close(bb[i], diag[i]**2)
        4.times do |j|
          expect_close(mu_at(mu, i, j), lower[i][j])
        end
      end
    end
  end

  describe "高次元・悪条件・多様な数値型 (Float の範囲内)" do
    it "高次元基底 (30x30 の M = L * D) で厳密解と一致する" do
      n = 30
      lower = Array.new(n) do |i|
        Array.new(n) do |j|
          if i == j
            1
          elsif j < i
            ((i * 5 + j * 3) % 5) - 2
          else
            0
          end
        end
      end
      diag = Array.new(n) { |i| (i.even? ? 1 : -1) * ((i % 7) + 1) }
      basis = build_ld_basis(lower, diag)

      gso = described_class.new(basis)
      gso.compute

      bb = gso.get_bb
      mu = gso.get_mu

      n.times do |i|
        expect_close(bb[i], diag[i]**2, rel_tol: 1e-9, abs_tol: 1e-9)
        n.times do |j|
          expect_close(mu_at(mu, i, j), lower[i][j], rel_tol: 1e-9, abs_tol: 1e-9)
        end
      end
    end

    it "各行のノルム比が昇順に大きい基底 (1 〜 10^6) を正しく計算する" do
      lower = [
        [1, 0, 0, 0],
        [2, 1, 0, 0],
        [-3, 1, 1, 0],
        [1, -2, 3, 1]
      ]
      diag = [1, 10**2, 10**4, 10**6]
      basis = build_ld_basis(lower, diag)

      gso = described_class.new(basis)
      gso.compute

      bb = gso.get_bb
      mu = gso.get_mu

      4.times do |i|
        expect_close(bb[i], diag[i]**2)
        4.times { |j| expect_close(mu_at(mu, i, j), lower[i][j]) }
      end
    end

    it "悪条件 (ほぼ平行なベクトル, k = 100) で B_1 の正値性と精度を保つ" do
      # b0 = (100, 1), b1 = (101, 1), det = -1
      # B0 = 10001, mu_{1,0} = 10101 / 10001, B1 = 1 / 10001
      basis = Berylll::Basis.new(Matrix[[100, 1], [101, 1]])
      gso = described_class.new(basis)
      gso.compute

      bb = gso.get_bb
      mu = gso.get_mu

      expect_close(bb[0], 10_001)
      expect_close(mu_at(mu, 1, 0), Rational(10_101, 10_001))
      expect_close(bb[1], Rational(1, 10_001), rel_tol: 1e-6, abs_tol: 1e-10)
    end

    it "Rational 要素の基底で正しく計算する" do
      basis = Berylll::Basis.new(
        Matrix[
          [Rational(1, 2), Rational(1, 3)],
          [Rational(1, 5), Rational(1, 7)]
        ]
      )
      gso = described_class.new(basis)
      gso.compute

      bb = gso.get_bb
      mu = gso.get_mu

      # B0 = 1/4 + 1/9 = 13/36
      # <b1, b0> = 1/10 + 1/21 = 31/210
      # mu_{1,0} = (31/210) / (13/36) = 186/455
      # det = 1/14 - 1/15 = 1/210 => B1 = (1/210)^2 / (13/36) = 1 / 15925
      expect_close(bb[0], Rational(13, 36))
      expect_close(mu_at(mu, 1, 0), Rational(186, 455))
      expect_close(bb[1], Rational(1, 15_925))
    end

    it "小スケールの Float 基底 (1e-6) を正しく計算する" do
      s = 1e-6
      basis = Berylll::Basis.new(
        Matrix[
          [3.0 * s, 4.0 * s],
          [0.0, 5.0 * s]
        ]
      )
      gso = described_class.new(basis)
      gso.compute

      bb = gso.get_bb
      mu = gso.get_mu

      # B0 = 25 * s^2, mu_{1,0} = 20/25 = 0.8, B1 = 9 * s^2
      expect_close(bb[0], 25.0 * (s**2), rel_tol: 1e-12, abs_tol: 0.0)
      expect_close(mu_at(mu, 1, 0), 0.8, rel_tol: 1e-12, abs_tol: 1e-15)
      expect_close(bb[1], 9.0 * (s**2), rel_tol: 1e-12, abs_tol: 0.0)
    end
  end

  describe "数学的不変条件・スケーリング則・ランダム検証" do
    it "基底全体を c 倍すると mu は不変で B は c^2 倍になる" do
      mat = Matrix[
        [1, 2, -1],
        [3, -1, 4],
        [-2, 5, 1]
      ]
      c = -7

      gso1 = described_class.new(Berylll::Basis.new(mat))
      gso2 = described_class.new(Berylll::Basis.new(mat * c))
      gso1.compute
      gso2.compute

      3.times do |i|
        expect_close(gso2.get_bb[i], gso1.get_bb[i] * (c**2))
        3.times do |j|
          expect_close(mu_at(gso2.get_mu, i, j), mu_at(gso1.get_mu, i, j))
        end
      end
    end

    it "第 i ベクトルのみ c 倍すると B_i は c^2 倍、mu_{i,j} は c 倍、mu_{k,i} は 1/c 倍になる" do
      rows = [
        [1, 2, 0],
        [-2, -1, 1],
        [0, -3, 2]
      ]
      c = 5
      scaled_rows = [
        rows[0],
        rows[1].map { |v| v * c },
        rows[2]
      ]

      gso1 = described_class.new(Berylll::Basis.new(Matrix.rows(rows)))
      gso2 = described_class.new(Berylll::Basis.new(Matrix.rows(scaled_rows)))
      gso1.compute
      gso2.compute

      expect_close(gso2.get_bb[0], gso1.get_bb[0])
      expect_close(gso2.get_bb[1], gso1.get_bb[1] * (c**2))
      expect_close(gso2.get_bb[2], gso1.get_bb[2])
      expect_close(mu_at(gso2.get_mu, 1, 0), mu_at(gso1.get_mu, 1, 0) * c)
      expect_close(mu_at(gso2.get_mu, 2, 1), mu_at(gso1.get_mu, 2, 1) / c.to_f)
      expect_close(mu_at(gso2.get_mu, 2, 0), mu_at(gso1.get_mu, 2, 0))
    end

    it "固定シードのランダムフルランク基底でグラム行列復元と体積保存を常に満たす" do
      rng = Random.new(2026)

      20.times do
        rank = rng.rand(1..6)
        dim = rng.rand(rank..10)
        mat = random_full_rank_matrix(rng, rank, dim, bound: 20)
        basis = Berylll::Basis.new(mat)

        gso = described_class.new(basis)
        gso.compute

        bb = gso.get_bb
        mu = gso.get_mu

        verify_gram_reconstruction(basis, bb, mu, rank)

        # 行列式 (格子体積の 2 乗): prod(B_i) == det(M * M^T)
        gram_det = (mat * mat.transpose).determinant
        expect_close(bb.reduce(1, :*), gram_det, rel_tol: 1e-8, abs_tol: 1e-8)
      end
    end
  end

  describe "防御的コピー・異常系 (設計方針に応じて調整)" do
    it "get_bb / get_mu の戻り値を外部から破壊的に変更しても内部状態が壊れない" do
      basis = Berylll::Basis.new(Matrix[[3, 1], [2, 2]])
      gso = described_class.new(basis)
      gso.compute

      bb = gso.get_bb
      bb[0] = -999 unless bb.frozen?
      expect_close(gso.get_bb[0], 10)

      mu = gso.get_mu
      if mu.is_a?(Matrix)
        mu[1, 0] = 999 unless mu.frozen?
      elsif !mu.frozen? && !mu[1].frozen?
        mu[1][0] = 999
      end
      expect_close(mu_at(gso.get_mu, 1, 0), Rational(4, 5))
    end

    it "Basis 以外 (nil / Matrix / Array) を渡すと例外を発生させる" do
      expect { described_class.new(nil) }.to raise_error(StandardError)
      expect { described_class.new(Matrix[[1, 0], [0, 1]]) }.to raise_error(StandardError)
      expect { described_class.new([[1, 0], [0, 1]]) }.to raise_error(StandardError)
    end
  end

  describe "#gso_update_swap" do
    # 設計に応じて 1 行で切り替えられるようラップ
    # gso_update_swap(k) 内部で @basis.swap(k, k - 1) を呼ぶ設計なら basis.swap の行を削除してください
    def perform_swap(basis, gso, k)
      basis.swap(k, k - 1)
      gso.gso_update_swap(k)
    end

    # 2 つの GSO インスタンスの B と mu が全要素で一致することを検証
    def expect_same_gso(actual_gso, expected_gso, rank, rel_tol: 1e-10, abs_tol: 1e-12)
      actual_bb = actual_gso.get_bb
      expected_bb = expected_gso.get_bb
      actual_mu = actual_gso.get_mu
      expected_mu = expected_gso.get_mu

      rank.times do |i|
        expect_close(actual_bb[i], expected_bb[i], rel_tol: rel_tol, abs_tol: abs_tol)
        rank.times do |j|
          expect_close(
            mu_at(actual_mu, i, j),
            mu_at(expected_mu, i, j),
            rel_tol: rel_tol,
            abs_tol: abs_tol
          )
        end
      end
    end

    context "厳密解による基本検証" do
      it "2x2 基底で gso_update_swap(1) が厳密解と一致する" do
        # 前: b0 = (3, 1), b1 = (2, 2) => B = [10, 8/5], mu_{1,0} = 4/5
        # 後: b0 = (2, 2), b1 = (3, 1) => B = [8, 2],    mu_{1,0} = 1
        basis = Berylll::Basis.new(Matrix[[3, 1], [2, 2]])
        gso = described_class.new(basis)
        gso.compute

        perform_swap(basis, gso, 1)

        bb = gso.get_bb
        mu = gso.get_mu

        aggregate_failures do
          expect_close(bb[0], 8)
          expect_close(bb[1], 2)
          expect_close(mu_at(mu, 0, 0), 1)
          expect_close(mu_at(mu, 0, 1), 0)
          expect_close(mu_at(mu, 1, 0), 1)
          expect_close(mu_at(mu, 1, 1), 1)
        end
      end

      it "4x4 基底の中間位置 k = 2 で j < k-1 と i > k の更新を含む全要素が厳密解と一致する" do
        lower = [
          [1, 0, 0, 0],
          [2, 1, 0, 0],
          [-1, 3, 1, 0],
          [4, -2, 5, 1]
        ]
        diag = [1, 2, 1, 3]
        basis = build_ld_basis(lower, diag)
        gso = described_class.new(basis)
        gso.compute

        perform_swap(basis, gso, 2)

        bb = gso.get_bb
        mu = gso.get_mu

        aggregate_failures do
          expect_close(bb[0], 1)
          expect_close(bb[1], 37)
          expect_close(bb[2], Rational(4, 37))
          expect_close(bb[3], 9)

          # j < k - 1: mu_{1,0} と mu_{2,0} の入れ替え
          expect_close(mu_at(mu, 1, 0), -1)
          expect_close(mu_at(mu, 2, 0), 2)
          # (k, k - 1)
          expect_close(mu_at(mu, 2, 1), Rational(12, 37))
          # i > k: mu_{3,1}, mu_{3,2} の更新 (mu_{3,0} は不変)
          expect_close(mu_at(mu, 3, 0), 4)
          expect_close(mu_at(mu, 3, 1), Rational(-19, 37))
          expect_close(mu_at(mu, 3, 2), -17)
        end
        verify_gram_reconstruction(basis, bb, mu, 4)
      end

      it "mu_{k, k-1} == 0 のとき B と該当列が単純に交換される" do
        lower = [
          [1, 0, 0, 0],
          [2, 1, 0, 0],
          [-3, 0, 1, 0],
          [1, 4, -5, 1]
        ]
        diag = [1, 2, 3, 1]
        basis = build_ld_basis(lower, diag)
        gso = described_class.new(basis)
        gso.compute

        perform_swap(basis, gso, 2)

        bb = gso.get_bb
        mu = gso.get_mu

        aggregate_failures do
          expect_close(bb[0], 1)
          expect_close(bb[1], 9)
          expect_close(bb[2], 4)
          expect_close(bb[3], 1)
          expect_close(mu_at(mu, 1, 0), -3)
          expect_close(mu_at(mu, 2, 0), 2)
          expect_close(mu_at(mu, 2, 1), 0)
          expect_close(mu_at(mu, 3, 0), 1)
          expect_close(mu_at(mu, 3, 1), -5)
          expect_close(mu_at(mu, 3, 2), 4)
        end
      end
    end

    context "境界インデックス・再計算との完全一致・不変条件" do
      let(:mat5) do
        Matrix[
          [1, 2, -1, 0, 3],
          [0, 1, 4, -2, 1],
          [3, -1, 2, 5, 0],
          [-2, 3, 1, 1, 4],
          [2, 0, -3, 4, -1]
        ]
      end

      it "すべての有効インデックス k = 1..n-1 (先頭・中間・末尾) で一から compute した結果と一致する" do
        (1...mat5.row_count).each do |k|
          basis = Berylll::Basis.new(mat5)
          gso = described_class.new(basis)
          gso.compute

          perform_swap(basis, gso, k)

          fresh_gso = described_class.new(basis)
          fresh_gso.compute

          expect_same_gso(gso, fresh_gso, mat5.row_count)
          verify_gram_reconstruction(basis, gso.get_bb, gso.get_mu, mat5.row_count)
        end
      end

      it "同じ k で 2 回連続適用すると元の B と mu に戻る (対合性)" do
        basis = Berylll::Basis.new(mat5)
        gso = described_class.new(basis)
        gso.compute

        orig_bb = gso.get_bb.dup
        orig_mu = gso.get_mu.is_a?(Matrix) ? gso.get_mu.clone : gso.get_mu.map(&:dup)

        perform_swap(basis, gso, 2)
        perform_swap(basis, gso, 2)

        mat5.row_count.times do |i|
          expect_close(gso.get_bb[i], orig_bb[i])
          mat5.row_count.times do |j|
            expect_close(mu_at(gso.get_mu, i, j), mu_at(orig_mu, i, j))
          end
        end
      end

      it "無関係な領域 (B_j for j != k-1, k および mu_{i,j} for i < k-1 等) を変更しない" do
        basis = Berylll::Basis.new(mat5)
        gso = described_class.new(basis)
        gso.compute

        before_bb = gso.get_bb.dup
        before_mu = gso.get_mu.is_a?(Matrix) ? gso.get_mu.clone : gso.get_mu.map(&:dup)

        k = 3 # 影響を受けるのは index 2, 3 のみ
        perform_swap(basis, gso, k)

        after_bb = gso.get_bb
        after_mu = gso.get_mu

        [0, 1, 4].each { |i| expect(after_bb[i]).to eq(before_bb[i]) }
        expect(mu_at(after_mu, 1, 0)).to eq(mu_at(before_mu, 1, 0))
        expect(mu_at(after_mu, 4, 0)).to eq(mu_at(before_mu, 4, 0))
        expect(mu_at(after_mu, 4, 1)).to eq(mu_at(before_mu, 4, 1))
      end

      it "連続 swap (末尾を先頭まで運ぶ deep_insertion 相当) でも一からの compute と一致する" do
        basis = Berylll::Basis.new(mat5)
        gso = described_class.new(basis)
        gso.compute

        (mat5.row_count - 1).downto(1) do |k|
          perform_swap(basis, gso, k)
        end

        fresh_gso = described_class.new(basis)
        fresh_gso.compute

        expect_same_gso(gso, fresh_gso, mat5.row_count, rel_tol: 1e-9, abs_tol: 1e-9)
      end

      it "非正方 (ランク < 環境次元, 3x6) の基底でも正しく更新する" do
        mat = Matrix[
          [1, 0, 2, -1, 3, 0],
          [2, 3, -1, 0, 1, 4],
          [-1, 2, 4, 2, 0, -3]
        ]
        basis = Berylll::Basis.new(mat)
        gso = described_class.new(basis)
        gso.compute

        perform_swap(basis, gso, 1)
        perform_swap(basis, gso, 2)

        fresh_gso = described_class.new(basis)
        fresh_gso.compute

        expect_same_gso(gso, fresh_gso, 3)
        verify_gram_reconstruction(basis, gso.get_bb, gso.get_mu, 3)
      end

      it "高次元 (30x30) での複数回 swap が再計算結果と一致する" do
        n = 30
        lower = Array.new(n) do |i|
          Array.new(n) do |j|
            if i == j
              1
            elsif j < i
              ((i * 5 + j * 3) % 5) - 2
            else
              0
            end
          end
        end
        diag = Array.new(n) { |i| (i.even? ? 1 : -1) * ((i % 7) + 1) }
        basis = build_ld_basis(lower, diag)
        gso = described_class.new(basis)
        gso.compute

        [1, 15, 29, 14, 15, 2].each { |k| perform_swap(basis, gso, k) }

        fresh_gso = described_class.new(basis)
        fresh_gso.compute

        expect_same_gso(gso, fresh_gso, n, rel_tol: 1e-8, abs_tol: 1e-8)
      end
    end

    context "大きい mu・ランダム連続 swap" do
      it "mu_{k, k-1} が大きいケース (10^3) でも再計算結果と一致する" do
        lower = [
          [1, 0, 0],
          [10**3, 1, 0],
          [-10**3, 10**3, 1]
        ]
        diag = [1, 1, 1]
        basis = build_ld_basis(lower, diag)
        gso = described_class.new(basis)
        gso.compute

        perform_swap(basis, gso, 2)

        fresh_gso = described_class.new(basis)
        fresh_gso.compute

        expect_same_gso(gso, fresh_gso, 3, rel_tol: 1e-6, abs_tol: 1e-8)
      end

      it "固定シードのランダム基底に対してランダムな連続 swap 列が一からの compute と一致する" do
        rng = Random.new(2026)

        15.times do
          rank = rng.rand(2..6)
          dim = rng.rand(rank..10)
          mat = random_full_rank_matrix(rng, rank, dim, bound: 15)
          basis = Berylll::Basis.new(mat)

          gso = described_class.new(basis)
          gso.compute
          vol_sq_initial = gso.get_bb.reduce(1, :*)

          10.times do
            k = rng.rand(1...rank)
            perform_swap(basis, gso, k)
          end

          fresh_gso = described_class.new(basis)
          fresh_gso.compute

          expect_same_gso(gso, fresh_gso, rank, rel_tol: 1e-8, abs_tol: 1e-8)
          expect_close(gso.get_bb.reduce(1, :*), vol_sq_initial, rel_tol: 1e-8, abs_tol: 1e-8)
          verify_gram_reconstruction(basis, gso.get_bb, gso.get_mu, rank, rel_tol: 1e-8, abs_tol: 1e-8)
        end
      end
    end

    context "異常系 (設計方針に応じて例外型を調整)" do
      let(:basis) { Berylll::Basis.new(Matrix[[1, 2, 0], [0, 1, 3], [2, 0, 1]]) }

      it "範囲外インデックス (k = 0, k < 0, k >= n) で例外を発生させる" do
        gso = described_class.new(basis)
        gso.compute

        expect { gso.gso_update_swap(0) }.to raise_error(StandardError)
        expect { gso.gso_update_swap(-1) }.to raise_error(StandardError)
        expect { gso.gso_update_swap(3) }.to raise_error(StandardError)
        expect { gso.gso_update_swap(100) }.to raise_error(StandardError)
      end

      it "1x1 基底では有効な隣接 swap が存在せず例外を発生させる" do
        small_basis = Berylll::Basis.new(Matrix[[7]])
        gso = described_class.new(small_basis)
        gso.compute

        expect { gso.gso_update_swap(0) }.to raise_error(StandardError)
        expect { gso.gso_update_swap(1) }.to raise_error(StandardError)
      end

      it "非整数インデックスで例外を発生させる" do
        gso = described_class.new(basis)
        gso.compute

        expect { gso.gso_update_swap("1") }.to raise_error(StandardError)
        expect { gso.gso_update_swap(nil) }.to raise_error(StandardError)
        expect { gso.gso_update_swap(1.5) }.to raise_error(StandardError)
      end

      it "compute 実行前に呼ぶと例外を発生させる" do
        gso = described_class.new(basis)

        expect { gso.gso_update_swap(1) }.to raise_error(StandardError)
      end
    end
  end

describe "#slope" do
    # 定義に沿った参照計算 (y_i = log_base(B_i) = log_base(||b_i*||^2) の OLS 回帰)
    def expected_slope_from_bb(bb, base)
      n = bb.size
      i_mean = (n - 1) / 2.0
      ys = bb.map { |b| Math.log(b.to_f, base.to_f) }
      y_mean = ys.sum / n
      num = ys.each_with_index.sum { |y, i| (i - i_mean) * (y - y_mean) }
      den = n * (n * n - 1) / 12.0
      num / den
    end

    context "厳密解による基本検証" do
      it "2x2 の幾何級数基底 (||b*|| = [8, 4], B = [64, 16]) で複数の底に対して厳密解と一致する" do
        basis = build_ld_basis([[1, 0], [3, 1]], [8, 4])
        gso = described_class.new(basis)
        gso.compute

        aggregate_failures do
          expect_close(gso.slope(2), -2.0)
          expect_close(gso.slope(Math::E), -2.0 * Math.log(2))
          expect_close(gso.slope(10), -2.0 * Math.log10(2))
        end
      end

      it "2x2 の一般的な整数基底 (Matrix[[3, 1], [2, 2]]) で厳密解と一致する" do
        # B = [10, 8/5] => B1 / B0 = 4 / 25
        basis = Berylll::Basis.new(Matrix[[3, 1], [2, 2]])
        gso = described_class.new(basis)
        gso.compute

        expect_close(gso.slope(Math::E), Math.log(4.0 / 25.0))
        expect_close(gso.slope(2), Math.log2(4.0 / 25.0))
      end

      it "ノルムが増加する基底では正の傾きを返す" do
        basis = build_ld_basis([[1, 0], [-2, 1]], [1, 4])
        gso = described_class.new(basis)
        gso.compute

        expect_close(gso.slope(2), 4.0)
      end

      it "全 ||b_i*|| の絶対値が等しい基底 (負の符号混在) では傾きが 0 になる" do
        lower = [
          [1, 0, 0, 0],
          [2, 1, 0, 0],
          [-1, 3, 1, 0],
          [4, -2, 1, 1]
        ]
        basis = build_ld_basis(lower, [5, -5, 5, -5])
        gso = described_class.new(basis)
        gso.compute

        aggregate_failures do
          expect_close(gso.slope(2), 0.0)
          expect_close(gso.slope(Math::E), 0.0)
          expect_close(gso.slope(10), 0.0)
        end
      end

      it "6x6 の非直交な厳密 GSA 基底 (||b_i*|| = 32 * 2^-i) で各底の傾きが一致する" do
        lower = [
          [1, 0, 0, 0, 0, 0],
          [-2, 1, 0, 0, 0, 0],
          [1, 3, 1, 0, 0, 0],
          [3, -1, 2, 1, 0, 0],
          [-1, 2, -3, 1, 1, 0],
          [2, 1, 1, -2, 3, 1]
        ]
        diag = [32, 16, 8, 4, 2, 1]
        basis = build_ld_basis(lower, diag)
        gso = described_class.new(basis)
        gso.compute

        aggregate_failures do
          expect_close(gso.slope(2), -2.0)
          expect_close(gso.slope(4), -1.0)
          expect_close(gso.slope(Math::E), -2.0 * Math.log(2))
          expect_close(gso.slope(10), -2.0 * Math.log10(2))
        end
      end

      it "GSA に厳密に従わないノルム列でも最小二乗回帰の厳密値と一致する" do
        # log2(B_i) = [8, 4, 6, 0]
        # mean(i) = 1.5, mean(y) = 4.5, sum((i-1.5)(y-4.5)) = -11.0, sum((i-1.5)^2) = 5
        # slope = -11.0 / 5 = -2.2
        lower = [
          [1, 0, 0, 0],
          [2, 1, 0, 0],
          [-1, 3, 1, 0],
          [4, -2, 1, 1]
        ]
        basis = build_ld_basis(lower, [16, 4, 8, 1])
        gso = described_class.new(basis)
        gso.compute

        expect_close(gso.slope(2), -2.2)
        expect_close(gso.slope(Math::E), -2.2 * Math.log(2))
      end

      it "非正方 (ランク < 環境次元, 3x6) の基底で列数ではなくランクを用いて計算する" do
        # B = [2, 8, 32] => log2(B_i) = [1, 3, 5] => slope(2) = 2.0
        mat = Matrix[
          [1, 0, 0, 1, 0, 0],
          [1, 2, 0, 1, 2, 0],
          [2, -2, 4, 2, -2, 4]
        ]
        basis = Berylll::Basis.new(mat)
        gso = described_class.new(basis)
        gso.compute

        expect_close(gso.slope(2), 2.0)
        expect_close(gso.slope(Math::E), 2.0 * Math.log(2))
      end
    end

    context "状態更新・不変性" do
      it "slope 呼び出しは Basis や GSO の内部状態を変更せず冪等である" do
        mat = Matrix[
          [1, 1, 1],
          [-1, 0, 2],
          [3, 5, 6]
        ]
        basis = Berylll::Basis.new(mat)
        gso = described_class.new(basis)
        gso.compute

        bb_before = gso.get_bb.dup
        mu_before = gso.get_mu.is_a?(Matrix) ? gso.get_mu.clone : gso.get_mu.map(&:dup)

        s1 = gso.slope(2)
        _other = gso.slope(10)
        s2 = gso.slope(2)

        expect(s2).to eq(s1)
        expect(gso.get_bb).to eq(bb_before)
        expect(gso.get_mu).to eq(mu_before)
        expect(basis[0]).to eq(Vector[1, 1, 1])
      end

      it "swap / gso_update_swap 後の新しい GSO 状態に対する傾きを返す" do
        mat = Matrix[
          [1, 1, 1],
          [-1, 0, 2],
          [3, 5, 6]
        ]
        basis = Berylll::Basis.new(mat)
        gso = described_class.new(basis)
        gso.compute

        basis.swap(2, 1)
        gso.gso_update_swap(2)

        fresh_gso = described_class.new(basis)
        fresh_gso.compute

        expect_close(gso.slope(2), fresh_gso.slope(2))
      end
    end

    context "数学的不変条件・ランダム検証" do
      it "底の変換公式 slope(b) = slope(a) / log_a(b) を満たす" do
        basis = Berylll::Basis.new(
          Matrix[
            [1, 2, -1, 0],
            [0, 3, 1, -2],
            [2, -1, 4, 1],
            [-1, 0, 2, 5]
          ]
        )
        gso = described_class.new(basis)
        gso.compute

        s_e = gso.slope(Math::E)
        [2, 3, 7, 10, 1.5].each do |b|
          expect_close(gso.slope(b), s_e / Math.log(b))
        end
      end

      it "基底全体を非ゼロ定数 c 倍 (負・大・分数) しても傾きは不変である" do
        mat = Matrix[
          [3, 0, 0, 0],
          [6, 5, 0, 0],
          [-3, 15, 2, 0],
          [3, -10, 6, 7]
        ]
        gso_base = described_class.new(Berylll::Basis.new(mat))
        gso_base.compute
        expected = gso_base.slope(2)

        [-7, 1000, Rational(1, 5)].each do |c|
          gso_scaled = described_class.new(Berylll::Basis.new(mat * c))
          gso_scaled.compute

          expect_close(gso_scaled.slope(2), expected)
        end
      end

      it "直交基底のベクトル順序を逆転すると傾きの符号が反転する" do
        rows = [
          [16, 0, 0, 0],
          [0, 4, 0, 0],
          [0, 0, 8, 0],
          [0, 0, 0, 1]
        ]
        gso_fwd = described_class.new(Berylll::Basis.new(Matrix.rows(rows)))
        gso_rev = described_class.new(Berylll::Basis.new(Matrix.rows(rows.reverse)))
        gso_fwd.compute
        gso_rev.compute

        expect_close(gso_fwd.slope(2), -2.2)
        expect_close(gso_rev.slope(2), -gso_fwd.slope(2))
      end

      it "単位下三角行列による行混合を変えても対角 (||b_i*||) が同じなら傾きは一致する" do
        diag = [16, 8, 4, 2]
        lower1 = Matrix.identity(4).to_a
        lower2 = [
          [1, 0, 0, 0],
          [5, 1, 0, 0],
          [-4, 3, 1, 0],
          [2, -7, 6, 1]
        ]
        gso1 = described_class.new(build_ld_basis(lower1, diag))
        gso2 = described_class.new(build_ld_basis(lower2, diag))
        gso1.compute
        gso2.compute

        expect_close(gso2.slope(2), gso1.slope(2))
      end

      it "厳密な GSA 基底で det(L)^2 との関係式 slope = 2/(n-1) * (log(det(L)^2)/n - log(B_0)) を満たす" do
        n = 5
        alpha = 0.75
        diag = Array.new(n) { |i| alpha**i }
        lower = Array.new(n) do |i|
          Array.new(n) { |j| i == j ? 1 : (j < i ? ((i + j) % 3) - 1 : 0) }
        end
        basis = build_ld_basis(lower, diag)
        gso = described_class.new(basis)
        gso.compute

        bb = gso.get_bb
        log_det_sq = bb.sum { |b| Math.log(b, 2) }
        log_b0 = Math.log(bb[0], 2)
        expected = (2.0 / (n - 1)) * (log_det_sq / n - log_b0)

        expect_close(gso.slope(2), expected)
      end

      it "固定シードのランダムフルランク基底で回帰の定義値と常に一致する" do
        rng = Random.new(2026)

        20.times do
          rank = rng.rand(2..8)
          dim = rng.rand(rank..12)
          mat = random_full_rank_matrix(rng, rank, dim, bound: 20)
          basis = Berylll::Basis.new(mat)

          gso = described_class.new(basis)
          gso.compute
          bb = gso.get_bb

          [2, Math::E, 10].each do |base|
            expect_close(gso.slope(base), expected_slope_from_bb(bb, base))
          end
        end
      end
    end

    context "高次元・境界スケール・多様な底 (Float の範囲内)" do
      it "高次元 (30x30) の非直交基底 (alpha = 0.9) で精度を保って計算する" do
        n = 30
        alpha = 0.9
        lower = Array.new(n) do |i|
          Array.new(n) do |j|
            if i == j
              1
            elsif j < i
              ((i + j) % 3) - 1
            else
              0
            end
          end
        end
        diag = Array.new(n) { |i| alpha**i }
        basis = build_ld_basis(lower, diag)
        gso = described_class.new(basis)
        gso.compute

        expect_close(gso.slope(Math::E), 2.0 * Math.log(alpha), rel_tol: 1e-9, abs_tol: 1e-10)
        expect_close(gso.slope(2), 2.0 * Math.log2(alpha), rel_tol: 1e-9, abs_tol: 1e-10)
      end

      it "小スケール (1e-6) の基底で正確に計算する" do
        s = 1e-6
        diag = [8.0 * s, 4.0 * s, 2.0 * s, 1.0 * s]
        basis = build_ld_basis(Matrix.identity(4).to_a, diag)
        gso = described_class.new(basis)
        gso.compute

        expect_close(gso.slope(2), -2.0)
      end

      it "極めて平坦なノルム変化 (alpha = 1 + 2^-20) でも精度を保つ" do
        alpha = 1.0 + (2.0**-20)
        diag = Array.new(4) { |i| alpha**i }
        basis = build_ld_basis(Matrix.identity(4).to_a, diag)
        gso = described_class.new(basis)
        gso.compute

        expect_close(gso.slope(Math::E), 2.0 * Math.log(alpha), rel_tol: 1e-6, abs_tol: 1e-12)
      end

      it "急峻なノルム変化 (||b_i*|| = [2^20, 2^10, 1]) で正確に計算する" do
        diag = [2**20, 2**10, 1]
        basis = build_ld_basis(Matrix.identity(3).to_a, diag)
        gso = described_class.new(basis)
        gso.compute

        expect_close(gso.slope(2), -20.0)
      end

      it "1 に極めて近い底 (1 + 1e-6) を渡しても計算できる" do
        base = 1.0 + 1e-6
        basis = build_ld_basis([[1, 0], [1, 1]], [2, 1])
        gso = described_class.new(basis)
        gso.compute

        expect_close(gso.slope(base), -2.0 * Math.log(2) / Math.log(base), rel_tol: 1e-7, abs_tol: 1e-6)
      end

      it "0 < base < 1 の底 (0.5) で符号が反転する (base > 1 のみ許可する設計なら例外テストへ移動)" do
        diag = [8, 4, 2, 1]
        basis = build_ld_basis(Matrix.identity(4).to_a, diag)
        gso = described_class.new(basis)
        gso.compute

        expect_close(gso.slope(0.5), 2.0)
      end

      it "Rational 要素の基底と有理数の底で正しく計算する" do
        lower = [
          [1, 0, 0, 0],
          [-2, 1, 0, 0],
          [3, -1, 1, 0],
          [1, 2, -3, 1]
        ]
        diag = [Rational(1, 1), Rational(2, 3), Rational(4, 9), Rational(8, 27)]
        basis = build_ld_basis(lower, diag)
        gso = described_class.new(basis)
        gso.compute

        expect_close(gso.slope(Rational(3, 2)), -2.0)
        expect_close(gso.slope(2), 2.0 * Math.log2(2.0 / 3.0))
      end
    end

    context "異常系・境界ケース (設計方針に応じて例外型を調整)" do
      let(:basis) { Berylll::Basis.new(Matrix[[1, 1, 1], [-1, 0, 2], [3, 5, 6]]) }

      it "1x1 基底 (直線が一意に定まらない) の場合に例外を発生させる" do
        small_basis = Berylll::Basis.new(Matrix[[7]])
        gso = described_class.new(small_basis)
        gso.compute

        expect { gso.slope(2) }.to raise_error(StandardError)
      end

      it "compute 実行前に呼ぶと例外を発生させる" do
        gso = described_class.new(basis)

        expect { gso.slope(2) }.to raise_error(StandardError)
      end

      it "不正な底 (0, 負値, 1, Infinity, NaN) で例外を発生させる" do
        gso = described_class.new(basis)
        gso.compute

        [0, 0.0, -2, -0.5, 1, 1.0, Float::INFINITY, Float::NAN].each do |invalid_base|
          expect { gso.slope(invalid_base) }.to raise_error(StandardError),
            "expected error for base=#{invalid_base.inspect}"
        end
      end

      it "数値以外の底 (String, nil) で例外を発生させる" do
        gso = described_class.new(basis)
        gso.compute

        expect { gso.slope("2") }.to raise_error(StandardError)
        expect { gso.slope(nil) }.to raise_error(StandardError)
      end
    end
  end
end
