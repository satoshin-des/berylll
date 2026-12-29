# frozen_string_literal: true

require 'matrix'

module Berylll
  class GSO
    # initialize the GSO
    #
    # == Arguments
    # [Basis] The lattice basis matrix to compute GSO-informations
    #
    # == Exception
    # [TypeError] Occurs if the value whose class is not Basis passed
    def initialize(basis)
      unless basis.is_a?(Basis)
        raise TypeError, "expected Basis, got #{basis.class}"
      end
      
      @basis = basis
      @n = @basis.get_basis.row_count
      @m = @basis.get_basis.column_count
      @mu = nil
      @bb = nil
    end
    
    # Computes the GSO-information with MGS-algorithm
    def compute
      @mu = Matrix.identity(@basis.rank).map(&:to_f)
      @b_star = @basis.get_basis.map(&:to_f)
      @bb = Vector.zero(@basis.rank).map(&:to_f)

      inv_bb = Vector.zero(@basis.rank).map(&:to_f)

      for i in 0..(@n - 1) do
        v = @basis[i].map(&:to_f)
        norm_sq_old = v.inner_product(v)
        norm_sq_new = norm_sq_old

        if i > 0
          2.times do
            # MGS algorithm
            for j in 0..(i - 1) do
              if inv_bb[j] == 0
                next
              end
              
              delta = v.inner_product(@b_star.row(j)) * inv_bb[j]
              @mu[i, j] += delta

              v -= delta * @b_star.row(j)
            end

            norm_sq_new = v.inner_product(v)
            if norm_sq_new >= 0.5 * norm_sq_old
              break
            end
            norm_sq_old = norm_sq_new
          end
        else
          norm_sq_new = norm_sq_old
        end

        @b_star[i, 0..-1] = v
        @bb[i] = norm_sq_new
        if @bb[i] > 0
          inv_bb[i] = 1.0 / @bb[i]
        else
          inv_bb[i] = 0.0
        end
      end
    end
    
    # Updates GSO-informations when swaps two basis vectors basis[k - 1] and basis[k]
    #
    # == Arguments
    # [Integer] index
    #
    # == Exception
    # [ArgumentError] Occurs if k or k-1 is out of range
    def gso_update_swap(k)
      unless 1 <= k and k < @n
        raise ArgumentError, "index is out of range"
      end

      nu = @mu[k, k - 1]
      bb = @bb[k] + nu * nu * @bb[k - 1]
      @mu[k, k - 1] = nu * @bb[k - 1] / bb
      @bb[k] *= @bb[k - 1] / bb
      @bb[k - 1] = bb
      
      for j in 0..(k - 2) do
        @mu[k - 1, j], @mu[k, j] = @mu[k, j], @mu[k - 1, j]
      end

      for i in (k + 1)..(@n - 1) do
        t = @mu[i, k]
        @mu[i, k] = @mu[i, k - 1] - nu * t
        @mu[i, k - 1] = t + @mu[k, k - 1] * @mu[i, k]
      end
    end
    
    # Updates GSO-informations with deep-insertion i k
    #
    # == Arguments
    # [Integer] index
    # [Integer] index
    #
    # == Exception
    # [TypeError] Occurs if the values whose classes are not Integer passed
    # [ArgumentError] Occurs if indices are out of range
    # [StandardError] Occurs if i = k
    def gso_update_deep_insertion(i, k)
      unless i.is_a?(Integer)
        raise TypeError, "expected Integer, got #{i.class}"
      end

      unless k.is_a?(Integer)
        raise TypeError, "expected Integer, got #{k.class}"
      end

      unless ((0 <= i and i < @n) and (0 <= k and k < @n)) and (k >= i)
        raise ArgumentError, "index is out of range"
      end

      if k == i
        raise StandardError, "index is invalid"
      end

      p = Array.new(@n, 0.0)
      d = Array.new(@n, 0.0)
      s = Array.new(@n, 0.0)

      p[k] = @bb[k]
      d[k] = @bb[k]
      (k - 1).downto(i) do |j|
        p[j] = @mu[k, j] * @bb[j]
        d[j] = d[j + 1] + @mu[k, j] * p[j]
      end

      k.downto(i + 1) do |j|
        tmp = @mu[k, j - 1] / d[j]
        (@n - 1).downto(k + 1) do |l|
          s[l] += @mu[l, j] * p[j]
          @mu[l, j] = @mu[l, j - 1] - tmp * s[l]
        end
        k.downto(j + 1) do |l|
          s[l] += @mu[l - 1, j] * p[j]
          @mu[l, j] = @mu[l - 1, j - 1] - tmp * s[l]
        end
      end

      tmp = 1.0 / d[i]

      (@n - 1).downto(k + 1) do |l|
        @mu[l, i] = tmp * (s[l] + @mu[l, i] * p[i])
      end
      k.downto(i + 2) do |l|
        @mu[l, i] = tmp * (s[l] + @mu[l - 1, i] * p[i])
      end

      @mu[i + 1, i] = tmp * p[i]
      for j in 0..(i - 1) do
        eps = @mu[k, j]
        k.downto(i + 1) do |l|
          @mu[l, j] = @mu[l - 1, j]
        end
        @mu[i, j] = eps
      end

      k.downto(i + 1) do |j|
        @bb[j] = d[j] * @bb[j - 1] / d[j - 1]
      end
      @bb[i] = d[i]
    end

    def gso_update_axpy(q, j, i)
      for k in 0..j do
        @mu[i, k] += q * @mu[j, k]
      end
    end
    
    # Computes GSA-slope with base
    #
    # == Arguments
    # [Numeric] base of logarithm
    #
    # == Returns
    # [Float] GSA-slope of the basis
    #
    # == Exception
    # [TypeError] Occurs if the value whose class is not Numeric passed
    # [ArgumentError] Occurs if the value that does not satisfy the condition of base of logarithm, Infinity, or NaN passed, or lattice rank is 1
    def slope(bas = Math.E)
      unless bas.is_a?(Numeric)
        raise TypeError, "Numeric expected, got #{bas.class}"
      end

      if bas <= 0 || bas == 1 || bas.infinite? || (bas.is_a?(Float) && bas.nan?)
        raise ArgumentError, "Augument does not satisfy the condition of base of logarithm"
      end

      if @n == 1
        raise ArgumentError, "GSA-slope of 1-dimensional lattice is not defined"
      end

      s = 0.0
      t = 0.0

      for i in 0..(@n - 1) do
        s += (i + 1) * Math.log(@bb[i], bas)
        t += Math.log(@bb[i], bas)
      end

      12.0 * (s - 0.5 * (@n + 1.0) * t) /(@n * (@n * @n - 1))
    end
    alias gsa_slope slope
    alias sl slope
    
    # Enumerates the shortest vector in the lattice
    #
    # == Arguments
    # [Integer] index
    # [Integer] index
    # [Float] parameter for enumeration
    #
    # == Returns
    # true if has solution
    # the coefficient vector of shortest vector
    #
    # == Exception
    # [TypeError] Occurs if the values whose classes are not Integer passed as index, or the value whose class is not Float did as parameter
    # [ArgumentError] Occurs if the parameter is invalid or indices are out of range
    def enumerate(start_idx, end_idx, delta = 0.99)
      unless start_idx.is_a?(Integer)
        raise TypeError, "expected Integer, got #{start_idx.class}"
      end

      unless end_idx.is_a?(Integer)
        raise TypeError, "expected Integer, got #{end_idx.class}"
      end

      unless delta.is_a?(Float)
        raise TypeError, "expected Float, got #{delta.class}"
      end
      
      if start_idx >= end_idx
        raise ArgumentError, "Indices are invalid"
      end

      unless (0 <= start_idx && start_idx < @n) && (0 <= end_idx && end_idx <= @n)
        raise ArgumentError, "Index is out of range"
      end

      if delta <= 0 || delta.nan? || delta.infinite?
        raise ArgumentError, "parameter for enumeration is invalid"
      end

      radius = delta * @bb[start_idx]
      has_solution = false
      d = end_idx - start_idx + 1
      r = Array.new(d + 1, 0.0)
      res = Vector.zero(d)
      v = Vector.zero(d)
      v[0] = 1
      width = Vector.zero(d)
      center = Vector.zero(d).map(&:to_f)
      rho = Vector.zero(d + 1).map(&:to_f)
      sigma = Matrix.zero(d + 1, d).map(&:to_f)

      for i in 0..(d - 1) do
        r[i] = i
      end
      
      k = 0
      last_nonzero = 0
      while true
        tmp = v[k].to_f - center[k]
        tmp *= tmp
        rho[k] = rho[k + 1] + tmp * @bb[k + start_idx]
        if rho[k] <= radius
          if k == 0
            has_solution = true
            res = v.dup
            if 0.99 * rho[0] < radius
              radius = 0.99 * rho[0]
            else
              radius *= 0.99
            end
          else
            k -= 1
            if r[k + 1] > r[k]
              r[k] = r[k + 1]
            end
            r[k].downto(k + 1) do |i|
              sigma[i, k] = sigma[i + 1, k] + @mu[i + start_idx, k + start_idx] * v[i]
            end
            center[k] = -sigma[k + 1, k]
            v[k] = center[k].round
            width[k] = 1
          end
        else
          k += 1
          if k == d
            return has_solution, res
          else
            r[k] = k
            if k >= last_nonzero
              last_nonzero = k
              v[k] += 1
            else
              if v[k] > center[k]
                v[k] -= width[k]
              else
                v[k] += width[k]
              end
              width[k] += 1
            end
          end
        end
      end
    end

    # Gets squared norm of GSO-vectors
    def get_bb
      @bb&.dup
    end
    
    # Gets GSO-coefficient matrix
    def get_mu
      @mu&.dup
    end
  end
end
